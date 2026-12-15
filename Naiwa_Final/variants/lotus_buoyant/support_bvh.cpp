// Exact minimum clearance between a posed scan and a bilinear height field.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>
#if defined(_WIN32)
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
using P = std::array<double,3>;
constexpr int TILE=8;
struct Node { P mid{},rad{}; int first=0,end=0,left=-1,right=-1; };
struct Tree {
    std::vector<P> points;
    std::vector<int> order;
    std::vector<Node> nodes;
    int build(int first,int end) {
        P low=points[order[first]],high=low;
        for(int i=first+1;i<end;++i) for(int k=0;k<3;++k) {
            double x=points[order[i]][k];low[k]=std::min(low[k],x);high[k]=std::max(high[k],x);
        }
        Node node;node.first=first;node.end=end;
        for(int k=0;k<3;++k){node.mid[k]=(low[k]+high[k])*.5;node.rad[k]=(high[k]-low[k])*.5;}
        int id=int(nodes.size());nodes.push_back(node);
        if(end-first>48) {
            int axis=int(std::max_element(node.rad.begin(),node.rad.end())-node.rad.begin());
            int middle=(first+end)/2;
            std::nth_element(order.begin()+first,order.begin()+middle,order.begin()+end,
                             [&](int a,int b){return points[a][axis]<points[b][axis];});
            int left=build(first,middle),right=build(middle,end);
            nodes[id].left=left;nodes[id].right=right;
        }
        return id;
    }
};
EXPORT void* build_scan(const double* p,int n) {
    if(n<=0)return nullptr;
    auto* t=new Tree;t->points.resize(n);t->order.resize(n);
    std::iota(t->order.begin(),t->order.end(),0);
    for(int i=0;i<n;++i)std::copy_n(p+3*i,3,t->points[i].begin());
    t->build(0,n);return t;
}
EXPORT void free_scan(void* t){delete static_cast<Tree*>(t);}
EXPORT void tile_maxima(const double* h,int nx,int ny,double* tiles) {
    int tx=(nx+TILE-1)/TILE,ty=(ny+TILE-1)/TILE;
    std::fill_n(tiles,tx*ty,-std::numeric_limits<double>::infinity());
    for(int i=0;i<nx;++i)for(int j=0;j<ny;++j) {
        double& mx=tiles[(i/TILE)*ty+j/TILE];mx=std::max(mx,h[i*ny+j]);
    }
}
struct Query {
    const Tree& tree;
    const double *m,*c,*h,*origin,*tiles;
    int nx,ny; double dx,cap;
    double best=std::numeric_limits<double>::infinity();
    int winner=-1,wi=-1,wj=-1,examined=0;
    double coord(const P& p,int k)const{return c[k]+p[0]*m[k]+p[1]*m[3+k]+p[2]*m[6+k];}
    void vertex(int id) {
        ++examined;const P& p=tree.points[id];
        double z=coord(p,2);if(z>=cap)return;
        double u=(coord(p,0)-origin[0])/dx,v=(coord(p,1)-origin[1])/dx;
        if(u<0||v<0||u>=nx-1||v>=ny-1)return;
        int x=int(u),y=int(v);double a=u-x,b=v-y;
        auto t=h+x*ny+y;
        double roof=(1-a)*(1-b)*t[0]+a*(1-b)*t[ny]+(1-a)*b*t[1]+a*b*t[ny+1];
        double gap=z-roof;
        if(gap<best||(gap==best&&(winner<0||id<winner))){best=gap;winner=id;wi=x;wj=y;}
    }
    double bound(int node)const{
        const auto& n=tree.nodes[node];P low,high;
        for(int k=0;k<3;++k){
            double mid=coord(n.mid,k),e=2.e-12;
            for(int a=0;a<3;++a)e+=std::abs(m[3*a+k])*n.rad[a];
            low[k]=mid-e;high[k]=mid+e;
        }
        constexpr auto inf=std::numeric_limits<double>::infinity();
        if(low[2]>=cap)return inf;
        int lx=int(std::floor((low[0]-origin[0])/dx)),ly=int(std::floor((low[1]-origin[1])/dx));
        int hx=int(std::floor((high[0]-origin[0])/dx))+1,hy=int(std::floor((high[1]-origin[1])/dx))+1;
        if(hx<1||hy<1||lx>=nx-1||ly>=ny-1)return inf;
        double top=-inf;int ty=(ny+TILE-1)/TILE;
        for(int i=std::max(0,lx)/TILE;i<=std::min(nx-1,hx)/TILE;++i)
            for(int j=std::max(0,ly)/TILE;j<=std::min(ny-1,hy)/TILE;++j)
                top=std::max(top,tiles[i*ty+j]);
        return low[2]-top;
    }
    void visit(int id,double lower) {
        if(!std::isfinite(lower)||lower>best+1.e-12)return;
        const auto& n=tree.nodes[id];
        if(n.left<0){for(int i=n.first;i<n.end;++i)vertex(tree.order[i]);return;}
        double l=bound(n.left),r=bound(n.right);
        if(l<r){visit(n.left,l);visit(n.right,r);}else{visit(n.right,r);visit(n.left,l);}
    }
};
EXPORT double clearance(void* object,const double* m,const double* c,const double* h,int nx,int ny,
                        const double* origin,double spacing,double cap,const double* tiles,int accelerated,int* out) {
    const auto& tree=*static_cast<Tree*>(object);
    Query q{tree,m,c,h,origin,tiles,nx,ny,spacing,cap};
    if(accelerated)q.visit(0,q.bound(0));
    else for(int i=0;i<int(tree.points.size());++i)q.vertex(i);
    out[0]=q.winner;out[1]=q.wi;out[2]=q.wj;out[3]=q.examined;return q.best;
}
