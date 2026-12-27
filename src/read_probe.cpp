// Windows x64. No file creation, mapping, writes or cache-control commands.
#define NOMINMAX
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>
#include <tuple>
#include <vector>
#include <cstdlib>
struct Range { int file; unsigned long long offset; unsigned size; };
struct Slot { OVERLAPPED op; void *data; unsigned expected; };
void require(bool ok){if(!ok){std::cerr<<"read probe error "<<GetLastError()<<"\n";std::exit(1);}}
int main(int argc,char **argv){
    require(argc==4);
    HANDLE files[2];
    unsigned long long limits[2];
    auto port=CreateIoCompletionPort(INVALID_HANDLE_VALUE,nullptr,0,0);
    require(port!=nullptr);
    for(int i=0;i<2;i++){
        files[i]=CreateFileA(argv[i+2],GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED,nullptr);
        LARGE_INTEGER bytes;
        require(files[i]!=INVALID_HANDLE_VALUE && GetFileSizeEx(files[i],&bytes));
        limits[i]=bytes.QuadPart;
        require(CreateIoCompletionPort(files[i],port,i,0)==port);
    }
    std::ifstream input(argv[1]);
    std::vector<Range> ranges;
    Range r;
    while(input>>r.file>>r.offset>>r.size){
        require(r.file>=0 && r.file<2 && r.offset%4096==0 && r.size%4096==0 &&
                r.size && r.size<=(3u<<20) && r.offset<limits[r.file] && r.size<=limits[r.file]-r.offset);
        ranges.push_back(r);
    }
    require(input.eof() && ranges.size()>1024);
    std::vector<Slot> slots(32);
    for(auto &s:slots){
        s.data=VirtualAlloc(nullptr,3u<<20,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
        require(s.data!=nullptr);
    }
    std::vector<std::tuple<int,int,unsigned>> configs={{8,16,3},{4,16,3},{8,8,3},{8,32,3},{8,16,2},{8,16,1}};
    for(int round=0;round<4;round++){
        if(round==1||round==3)std::reverse(configs.begin(),configs.end());
        for(auto [workers,depth,mib]:configs){
            std::vector<Range> jobs;
            unsigned long long total=0;
            for(size_t i=0;i<1024;i++){
                auto x=ranges[(i+round*(ranges.size()-1024)/3)];
                while(x.size){
                    unsigned n=std::min(x.size,mib<<20);
                    jobs.push_back({x.file,x.offset,n});
                    total+=n;x.offset+=n;x.size-=n;
                }
            }
            std::atomic<size_t> next{0},done{0};
            auto issue=[&](Slot &s){
                auto i=next.fetch_add(1);
                if(i>=jobs.size())return;
                auto x=jobs[i];
                s.op={};s.op.Offset=DWORD(x.offset);s.op.OffsetHigh=DWORD(x.offset>>32);s.expected=x.size;
                BOOL ok=ReadFile(files[x.file],s.data,x.size,nullptr,&s.op);
                require(ok || GetLastError()==ERROR_IO_PENDING);
            };
            std::vector<std::thread> threads;
            auto begin=std::chrono::steady_clock::now();
            for(int i=0;i<depth;i++)issue(slots[i]);
            for(int i=0;i<workers;i++)threads.emplace_back([&](){
                while(true){
                    DWORD n;ULONG_PTR key;OVERLAPPED *op;
                    require(GetQueuedCompletionStatus(port,&n,&key,&op,30000)!=0);
                    if(!op)break;
                    auto &s=*reinterpret_cast<Slot*>(op);
                    require(n==s.expected);
                    issue(s);
                    if(++done==jobs.size()){
                        for(int j=0;j<workers;j++)require(PostQueuedCompletionStatus(port,0,0,nullptr)!=0);
                    }
                }
            });
            for(auto &t:threads)t.join();
            double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
            require(done==jobs.size());
            std::cout<<round<<" "<<workers<<" "<<depth<<" "<<mib<<" "<<total<<" "<<sec<<std::endl;
        }
    }
    for(auto &s:slots)VirtualFree(s.data,0,MEM_RELEASE);
    for(auto f:files)CloseHandle(f);
    CloseHandle(port);
}
