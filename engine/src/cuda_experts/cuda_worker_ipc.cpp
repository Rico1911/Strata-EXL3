// Local isolated CUDA worker: same C ABI, no CUDA/HIP runtime in the proxy.
// Microsoft file mappings + events; explicit inherited handle list, no network listener.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include "../../include/strata/cuda_experts/cuda_experts_abi.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwchar>
#include <string>
#include <thread>
#include <vector>
namespace {
constexpr int H=2560, Rows=128, Entries=1280, BlobMax=3*1024*1024;
constexpr DWORD Timeout=30000;
enum Op { Count=1, Info, Open, Put, Get, Run, Probe, Close, Quit, PfOpen };
constexpr int PfCtx=2;
struct Shared {
    int op,ok,dev,slots,entries,rows,slot,n,nrows;
    SceDesc desc;
    uint64_t free_bytes,total_bytes,probe_bytes;
    double up,down,rt;
    char name[256],err[512];
    int pf_ctx,pf_T,pf_R,pf_G;
    uint64_t pf_map,pf_req,pf_resp,pf_bytes;
    int32_t ids[Entries],tok[Entries];
    alignas(64) unsigned char blob[BlobMax];
    alignas(64) float x[Rows*H],out[Entries*H];
};
template<typename T> T sym(HMODULE m,const char* n){return reinterpret_cast<T>(GetProcAddress(m,n));}
std::wstring directory(HMODULE m){
    wchar_t path[32768]; DWORD n=GetModuleFileNameW(m,path,32768);
    if(!n||n>=32768)return {};
    std::wstring p(path,n); auto i=p.find_last_of(L"\\/");
    return i==std::wstring::npos?L"":p.substr(0,i+1);
}
void copystr(char* d,int n,const char* s){if(d&&n>0)std::snprintf(d,(size_t)n,"%s",s?s:"");}
// the prompt path's shared block of one context: [header 64 KiB][meta][x16 tokens x H][y16 rows x H], 64 KiB aligned
struct PfHdr { volatile int tokens,groups,rows,ok,quit; volatile double ms,h2d,kern,d2h,worker_ms; };
struct PfLayout { size_t meta=0,x=0,y=0,total=0; };
size_t round64k(size_t b){return (b+65535)&~(size_t)65535;}
PfLayout pf_layout(int T,int R,int G){
    PfLayout l;l.meta=65536;
    l.x=l.meta+round64k(((size_t)2*G+1+(size_t)R)*4);
    l.y=l.x+round64k((size_t)T*H*2);
    l.total=l.y+round64k((size_t)R*H*2);return l;
}
bool pf_valid(int ctx,int T,int R,int G){return ctx>=0&&ctx<PfCtx&&T>0&&T<=65536&&R>0&&R<=262144&&G>0&&G<=4096;}
bool valid(const SceDesc* d,int slots,int entries,int rows){
    return d&&d->H==H&&d->FF==640&&d->blob_bytes>0&&d->blob_bytes<=BlobMax&&
        slots>0&&slots<=24576&&entries>0&&entries<=Entries&&rows>0&&rows<=Rows;
}
#ifdef SCE_WORKER
struct Api {
    HMODULE m=nullptr;
    sce_device_count_fn count=nullptr; sce_device_info_fn info=nullptr; sce_open_fn open=nullptr;
    sce_close_fn close=nullptr; sce_put_fn put=nullptr; sce_get_fn get=nullptr;
    sce_rows_fn x=nullptr,out=nullptr; sce_launch_fn launch=nullptr; sce_wait_fn wait=nullptr; sce_probe_fn probe=nullptr;
    sce_pf_init_fn pf_init=nullptr; sce_pf_register_fn pf_register=nullptr; sce_pf_launch_fn pf_launch=nullptr; sce_pf_wait_fn pf_wait=nullptr;
    sce_pf_times_fn pf_times=nullptr;
    bool init(){
        auto p=directory(nullptr)+L"strata_cuda_experts.dll";
        m=LoadLibraryW(p.c_str());if(!m)return false;
        auto v=sym<sce_abi_version_fn>(m,"sce_abi_version");
        count=sym<sce_device_count_fn>(m,"sce_device_count");info=sym<sce_device_info_fn>(m,"sce_device_info");
        open=sym<sce_open_fn>(m,"sce_open");close=sym<sce_close_fn>(m,"sce_close");
        put=sym<sce_put_fn>(m,"sce_put");get=sym<sce_get_fn>(m,"sce_get");
        x=sym<sce_rows_fn>(m,"sce_x_rows");out=sym<sce_rows_fn>(m,"sce_out_rows");
        launch=sym<sce_launch_fn>(m,"sce_launch");wait=sym<sce_wait_fn>(m,"sce_wait");probe=sym<sce_probe_fn>(m,"sce_probe");
        pf_init=sym<sce_pf_init_fn>(m,"sce_pf_init");pf_register=sym<sce_pf_register_fn>(m,"sce_pf_register");
        pf_launch=sym<sce_pf_launch_fn>(m,"sce_pf_launch");pf_wait=sym<sce_pf_wait_fn>(m,"sce_pf_wait");
        pf_times=sym<sce_pf_times_fn>(m,"sce_pf_times");
        return v&&v()==SCE_ABI_VERSION&&count&&info&&open&&close&&put&&get&&x&&out&&launch&&wait&&probe;
    }
    ~Api(){if(m)FreeLibrary(m);}
};
// one prompt context in the worker: its view of the shared block and a thread serving its requests
struct PfWorker {
    HANDLE map=nullptr,req=nullptr,resp=nullptr; uint8_t* view=nullptr; std::thread th; PfLayout lay;
    void stop(){
        if(th.joinable()){((PfHdr*)view)->quit=1;MemoryBarrier();SetEvent(req);th.join();}
        if(view)UnmapViewOfFile(view);
        for(HANDLE x:{map,req,resp})if(x)CloseHandle(x);
        map=req=resp=nullptr;view=nullptr;
    }
};
#else
struct Channel {
    HANDLE map=nullptr,request=nullptr,response=nullptr,process=nullptr;
    Shared* s=nullptr; bool active=false,pending=false,dead=false;
    int slots=0,entries=0,rows=0; size_t bytes=0;
    struct Pf { HANDLE map=nullptr,req=nullptr,resp=nullptr; uint8_t* view=nullptr; PfLayout lay; bool pending=false; } pf[PfCtx];
    void pf_close(Pf& p){
        if(p.view)UnmapViewOfFile(p.view);
        for(HANDLE x:{p.map,p.req,p.resp})if(x)CloseHandle(x);
        p=Pf{};
    }
    bool start(){
        if(process)return !dead;
        SECURITY_ATTRIBUTES sa{sizeof(sa),nullptr,TRUE};
        map=CreateFileMappingW(INVALID_HANDLE_VALUE,&sa,PAGE_READWRITE,0,sizeof(Shared),nullptr);
        request=CreateEventW(&sa,FALSE,FALSE,nullptr);
        response=CreateEventW(&sa,TRUE,FALSE,nullptr);
        HANDLE parent=nullptr;
        if(!map||!request||!response||!DuplicateHandle(GetCurrentProcess(),GetCurrentProcess(),
              GetCurrentProcess(),&parent,SYNCHRONIZE,TRUE,0)){cleanup();return false;}
        s=(Shared*)MapViewOfFile(map,FILE_MAP_ALL_ACCESS,0,0,sizeof(Shared));
        if(!s){CloseHandle(parent);cleanup();return false;}
        std::memset(s,0,sizeof(Shared));
        HMODULE self=nullptr;
        if(!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
             reinterpret_cast<LPCWSTR>(&directory),&self)){CloseHandle(parent);cleanup();return false;}
        auto exe=directory(self)+L"strata_cuda_worker.exe";
        std::wstring cmd=L"\""+exe+L"\"";
        HANDLE inherit[]={map,request,response,parent};
        for(auto h:inherit)cmd+=L" "+std::to_wstring((uintptr_t)h);
        SIZE_T size=0;InitializeProcThreadAttributeList(nullptr,1,0,&size);
        std::vector<unsigned char> attr(size);
        STARTUPINFOEXW si{};si.StartupInfo.cb=sizeof(si);si.lpAttributeList=(LPPROC_THREAD_ATTRIBUTE_LIST)attr.data();
        bool init=InitializeProcThreadAttributeList(si.lpAttributeList,1,0,&size)!=0;
        PROCESS_INFORMATION pi{};
        bool ok=init&&UpdateProcThreadAttribute(si.lpAttributeList,0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                 inherit,sizeof(inherit),nullptr,nullptr)&&
                 CreateProcessW(exe.c_str(),cmd.data(),nullptr,nullptr,TRUE,
                   EXTENDED_STARTUPINFO_PRESENT|CREATE_NO_WINDOW,nullptr,nullptr,&si.StartupInfo,&pi);
        if(init)DeleteProcThreadAttributeList(si.lpAttributeList);
        CloseHandle(parent);
        if(!ok){cleanup();return false;}
        CloseHandle(pi.hThread);process=pi.hProcess;
        // Child signals readiness only after validating backend exports.
        if(!wait_reply()){cleanup();return false;}
        return true;
    }
    bool send(int op){
        if(!process||dead)return false;
        s->op=op;s->ok=0;s->err[0]=0;
        ResetEvent(response);
        MemoryBarrier();
        return SetEvent(request)!=0;
    }
    bool wait_reply(){
        HANDLE hs[]={response,process};
        DWORD r=WaitForMultipleObjects(2,hs,FALSE,Timeout);
        if(r!=WAIT_OBJECT_0){dead=true;return false;}
        MemoryBarrier();return s->ok!=0;
    }
    bool call(int op){return send(op)&&wait_reply();}
    void cleanup(){
        if(process){
            if(!dead && !pending && s)call(Quit);
            if(WaitForSingleObject(process,2000)!=WAIT_OBJECT_0){TerminateProcess(process,1);WaitForSingleObject(process,2000);}
            CloseHandle(process);process=nullptr;
        }
        for(auto& p:pf)pf_close(p);
        if(s){UnmapViewOfFile(s);s=nullptr;}
        if(map)CloseHandle(map);if(request)CloseHandle(request);if(response)CloseHandle(response);
        map=request=response=nullptr;active=pending=dead=false;
    }
};
Channel& channel(){static Channel* c=new Channel;return *c;}
Channel* active(void* h){auto& c=channel();return h==&c&&c.active&&!c.dead?&c:nullptr;}
#endif
}
#ifdef SCE_WORKER
int wmain(int argc,wchar_t** argv){
    if(argc!=5)return 2;
    HANDLE hs[4];for(int i=0;i<4;++i)hs[i]=(HANDLE)(uintptr_t)_wcstoui64(argv[i+1],nullptr,10);
    Shared* s=(Shared*)MapViewOfFile(hs[0],FILE_MAP_ALL_ACCESS,0,0,sizeof(Shared));if(!s)return 3;
    Api a;
    if(!a.init()){s->ok=0;copystr(s->err,512,"worker backend load/ABI failure");SetEvent(hs[2]);return 4;}
    s->ok=1;SetEvent(hs[2]);
    void* h=nullptr;int slots=0,entries=0,rows=0;size_t bytes=0;
    PfWorker pfw[PfCtx];
    HANDLE waits[]={hs[3],hs[1]};
    for(;;){
        DWORD w=WaitForMultipleObjects(2,waits,FALSE,INFINITE);
        if(w!=WAIT_OBJECT_0+1)break;
        MemoryBarrier();s->ok=0;
        const int op=s->op;
        switch(op){
        case Count:s->ok=a.count();break;
        case Info:s->ok=a.info(s->dev,s->name,sizeof(s->name),&s->free_bytes,&s->total_bytes);break;
        case Open:
            if(!h&&valid(&s->desc,s->slots,s->entries,s->rows)){
                h=a.open(s->dev,&s->desc,s->slots,s->entries,s->rows,s->err,sizeof(s->err));
                if(h){slots=s->slots;entries=s->entries;rows=s->rows;bytes=(size_t)s->desc.blob_bytes;s->ok=1;}
            }break;
        case Put:if(h&&s->slot>=0&&s->slot<slots)s->ok=a.put(h,s->slot,s->blob);break;
        case Get:if(h&&s->slot>=0&&s->slot<slots)s->ok=a.get(h,s->slot,s->blob);break;
        case Run:
            if(h&&s->n>0&&s->n<=entries&&s->nrows>0&&s->nrows<=rows){
                std::memcpy(a.x(h),s->x,(size_t)s->nrows*H*sizeof(float));
                if(a.launch(h,s->n,s->ids,s->tok,s->nrows)&&a.wait(h)){
                    std::memcpy(s->out,a.out(h),(size_t)s->n*H*sizeof(float));s->ok=1;
                }
            }break;
        case Probe:s->ok=a.probe(s->dev,s->probe_bytes,&s->up,&s->down,&s->rt);break;
        case PfOpen:{
            const int ctx=s->pf_ctx;
            if(!h||!a.pf_init||!a.pf_register||!a.pf_launch||!a.pf_wait||!pf_valid(ctx,s->pf_T,s->pf_R,s->pf_G)||pfw[ctx].view)break;
            PfWorker& w=pfw[ctx];
            w.lay=pf_layout(s->pf_T,s->pf_R,s->pf_G);
            w.map=(HANDLE)(uintptr_t)s->pf_map;w.req=(HANDLE)(uintptr_t)s->pf_req;w.resp=(HANDLE)(uintptr_t)s->pf_resp;
            if(s->pf_bytes!=w.lay.total){w.stop();copystr(s->err,512,"prompt block size mismatch");break;}
            w.view=(uint8_t*)MapViewOfFile(w.map,FILE_MAP_ALL_ACCESS,0,0,w.lay.total);
            if(!w.view||!a.pf_register(h,w.view,w.lay.total)||!a.pf_init(h,ctx,s->pf_T,s->pf_R,s->pf_G)){
                w.stop();copystr(s->err,512,"prompt context: map/register/init failed");break;}
            HANDLE parent=hs[3];
            w.th=std::thread([&a,h,ctx,&w,parent](){
                PfHdr* hd=(PfHdr*)w.view;
                HANDLE ws[]={parent,w.req};
                for(;;){
                    if(WaitForMultipleObjects(2,ws,FALSE,INFINITE)!=WAIT_OBJECT_0+1)return;
                    MemoryBarrier();
                    if(hd->quit)return;
                    double ms=0;
                    LARGE_INTEGER q0,q1,qf;QueryPerformanceCounter(&q0);
                    const int ok=a.pf_launch(h,ctx,hd->tokens,hd->groups,hd->rows,(const int32_t*)(w.view+w.lay.meta),
                                             (const uint16_t*)(w.view+w.lay.x),(uint16_t*)(w.view+w.lay.y))&&a.pf_wait(h,ctx,&ms);
                    QueryPerformanceCounter(&q1);QueryPerformanceFrequency(&qf);
                    double h2=0,k2=0,d2=0;if(a.pf_times)a.pf_times(h,ctx,&h2,&k2,&d2);
                    hd->h2d=h2;hd->kern=k2;hd->d2h=d2;hd->worker_ms=1000.0*(double)(q1.QuadPart-q0.QuadPart)/(double)qf.QuadPart;
                    hd->ms=ms;hd->ok=ok;MemoryBarrier();SetEvent(w.resp);
                }
            });
            s->ok=1;
        }break;
        case Close:for(auto& w:pfw)w.stop();if(h){a.close(h);h=nullptr;}s->ok=1;break;
        case Quit:for(auto& w:pfw)w.stop();if(h){a.close(h);h=nullptr;}s->ok=1;MemoryBarrier();SetEvent(hs[2]);goto done;
        default:break;
        }
        MemoryBarrier();SetEvent(hs[2]);
    }
done:
    for(auto& w:pfw)w.stop();
    if(h)a.close(h);
    UnmapViewOfFile(s);for(auto h0:hs)CloseHandle(h0);
    return 0;
}
#else
extern "C" {
SCE_API int sce_abi_version(){return SCE_ABI_VERSION;}
SCE_API int sce_device_count(){auto& c=channel();return c.start()&&!c.pending&&c.call(Count)?c.s->ok:0;}
SCE_API int sce_device_info(int dev,char* name,int len,uint64_t* f,uint64_t* t){
    auto& c=channel();if(!c.start()||c.pending)return 0;
    c.s->dev=dev;if(!c.call(Info))return 0;
    copystr(name,len,c.s->name);if(f)*f=c.s->free_bytes;if(t)*t=c.s->total_bytes;return 1;
}
SCE_API int sce_probe(int dev,uint64_t bytes,double* up,double* down,double* rt){
    auto& c=channel();if(bytes<10240||bytes>(64ull<<20)||!c.start()||c.pending)return 0;
    c.s->dev=dev;c.s->probe_bytes=bytes;if(!c.call(Probe))return 0;
    if(up)*up=c.s->up;if(down)*down=c.s->down;if(rt)*rt=c.s->rt;return 1;
}
SCE_API void* sce_open(int dev,const SceDesc* d,int slots,int entries,int rows,char* err,int errlen){
    auto& c=channel();
    if(c.active||!valid(d,slots,entries,rows)||!c.start()){copystr(err,errlen,"worker unavailable or invalid/active handle");return nullptr;}
    c.s->dev=dev;c.s->desc=*d;c.s->slots=slots;c.s->entries=entries;c.s->rows=rows;
    if(!c.call(Open)){copystr(err,errlen,c.s->err[0]?c.s->err:"worker open failed");c.cleanup();return nullptr;}
    c.active=true;c.slots=slots;c.entries=entries;c.rows=rows;c.bytes=(size_t)d->blob_bytes;return &c;
}
SCE_API void sce_close(void* h){
    auto& c=channel();if(h!=&c)return;
    if(c.pending){c.wait_reply();c.pending=false;}
    c.cleanup();
}
SCE_API int sce_put(void* h,int slot,const void* b){
    auto* c=active(h);if(!c||c->pending||!b||slot<0||slot>=c->slots)return 0;
    c->s->slot=slot;std::memcpy(c->s->blob,b,c->bytes);return c->call(Put);
}
SCE_API int sce_get(void* h,int slot,void* b){
    auto* c=active(h);if(!c||c->pending||!b||slot<0||slot>=c->slots)return 0;
    c->s->slot=slot;if(!c->call(Get))return 0;std::memcpy(b,c->s->blob,c->bytes);return 1;
}
SCE_API float* sce_x_rows(void* h){auto* c=active(h);return c?c->s->x:nullptr;}
SCE_API float* sce_out_rows(void* h){auto* c=active(h);return c?c->s->out:nullptr;}
SCE_API int sce_launch(void* h,int n,const int32_t* slot,const int32_t* row,int nr){
    auto* c=active(h);if(!c||c->pending||!slot||!row||n<1||n>c->entries||nr<1||nr>c->rows)return 0;
    for(int i=0;i<n;++i)if(slot[i]<0||slot[i]>=c->slots||row[i]<0||row[i]>=nr)return 0;
    c->s->n=n;c->s->nrows=nr;std::memcpy(c->s->ids,slot,n*sizeof(int32_t));std::memcpy(c->s->tok,row,n*sizeof(int32_t));
    c->pending=c->send(Run);return c->pending;
}
SCE_API int sce_wait(void* h){auto* c=active(h);if(!c||!c->pending)return 0;bool ok=c->wait_reply();c->pending=false;return ok;}
SCE_API int sce_poll(void* h){auto* c=active(h);return c&&c->pending&&WaitForSingleObject(c->response,0)==WAIT_OBJECT_0&&c->s->ok;}
// the prompt path: a shared block and an event pair per context, handed to the worker (no inheritance, no names)
SCE_API int sce_pf_init(void* h,int ctx,int T,int R,int G){
    auto* c=active(h);if(!c||c->pending||!pf_valid(ctx,T,R,G))return 0;
    auto& p=c->pf[ctx];if(p.view)return p.lay.total==pf_layout(T,R,G).total;
    p.lay=pf_layout(T,R,G);
    p.map=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,(DWORD)(p.lay.total>>32),(DWORD)p.lay.total,nullptr);
    p.req=CreateEventW(nullptr,FALSE,FALSE,nullptr);p.resp=CreateEventW(nullptr,TRUE,FALSE,nullptr);
    if(!p.map||!p.req||!p.resp){c->pf_close(p);return 0;}
    p.view=(uint8_t*)MapViewOfFile(p.map,FILE_MAP_ALL_ACCESS,0,0,p.lay.total);
    HANDLE dm=nullptr,dq=nullptr,dr=nullptr;
    if(!p.view||!DuplicateHandle(GetCurrentProcess(),p.map,c->process,&dm,0,FALSE,DUPLICATE_SAME_ACCESS)||
       !DuplicateHandle(GetCurrentProcess(),p.req,c->process,&dq,0,FALSE,DUPLICATE_SAME_ACCESS)||
       !DuplicateHandle(GetCurrentProcess(),p.resp,c->process,&dr,0,FALSE,DUPLICATE_SAME_ACCESS)){c->pf_close(p);return 0;}
    std::memset(p.view,0,65536);
    c->s->pf_ctx=ctx;c->s->pf_T=T;c->s->pf_R=R;c->s->pf_G=G;
    c->s->pf_map=(uint64_t)(uintptr_t)dm;c->s->pf_req=(uint64_t)(uintptr_t)dq;c->s->pf_resp=(uint64_t)(uintptr_t)dr;c->s->pf_bytes=p.lay.total;
    if(!c->call(PfOpen)){c->pf_close(p);return 0;}   // (the worker owns the duplicated handles from here on)
    return 1;
}
SCE_API int sce_pf_register(void* h,void*,uint64_t){return active(h)!=nullptr;}
// the last finished call: H2D / kernels / D2H on the card, and (kern slot of worker_ms) the worker's launch->done wall
SCE_API int sce_pf_times(void* h,int ctx,double* h2d,double* kern,double* d2h){
    auto* c=active(h);if(!c||ctx<0||ctx>=PfCtx||!c->pf[ctx].view)return 0;
    PfHdr* hd=(PfHdr*)c->pf[ctx].view;if(h2d)*h2d=hd->h2d;if(kern)*kern=hd->kern;if(d2h)*d2h=hd->d2h;return 1;
}
SCE_API double sce_pf_worker_ms(void* h,int ctx){auto* c=active(h);return c&&ctx>=0&&ctx<PfCtx&&c->pf[ctx].view?((PfHdr*)c->pf[ctx].view)->worker_ms:0.0;}
SCE_API int sce_pf_buffers(void* h,int ctx,int32_t** meta,uint16_t** x16,uint16_t** y16){
    auto* c=active(h);if(!c||ctx<0||ctx>=PfCtx||!c->pf[ctx].view)return 0;
    auto& p=c->pf[ctx];
    if(meta)*meta=(int32_t*)(p.view+p.lay.meta);if(x16)*x16=(uint16_t*)(p.view+p.lay.x);if(y16)*y16=(uint16_t*)(p.view+p.lay.y);
    return 1;
}
SCE_API int sce_pf_launch(void* h,int ctx,int tokens,int groups,int rows,const int32_t* meta,const uint16_t* x16,uint16_t* y16){
    auto* c=active(h);if(!c||ctx<0||ctx>=PfCtx||!c->pf[ctx].view)return 0;
    auto& p=c->pf[ctx];
    if(p.pending||meta!=(const int32_t*)(p.view+p.lay.meta)||(tokens>0&&x16!=(const uint16_t*)(p.view+p.lay.x))||
       y16!=(uint16_t*)(p.view+p.lay.y))return 0;
    PfHdr* hd=(PfHdr*)p.view;hd->tokens=tokens;hd->groups=groups;hd->rows=rows;hd->ok=0;hd->quit=0;
    ResetEvent(p.resp);MemoryBarrier();
    p.pending=SetEvent(p.req)!=0;return p.pending;
}
SCE_API int sce_pf_wait(void* h,int ctx,double* ms){
    auto* c=active(h);if(!c||ctx<0||ctx>=PfCtx||!c->pf[ctx].pending)return 0;
    auto& p=c->pf[ctx];p.pending=false;
    HANDLE ws[]={p.resp,c->process};
    if(WaitForMultipleObjects(2,ws,FALSE,Timeout)!=WAIT_OBJECT_0){c->dead=true;return 0;}
    MemoryBarrier();PfHdr* hd=(PfHdr*)p.view;if(ms)*ms=hd->ms;return hd->ok!=0;
}
}
#endif
