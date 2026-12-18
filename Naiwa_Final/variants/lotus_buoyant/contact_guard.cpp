// Narrow-phase queries for the moving closed scan. No integration or forces here.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
#if defined(_WIN32)
#define EXPORTED extern "C" __declspec(dllexport)
#else
#define EXPORTED extern "C"
#endif
namespace {
using Point = std::array<double,3>;
inline Point transform(const double* p, const double* R, const double* t) {
    Point q;
    for (int k=0; k<3; ++k) q[k] = t[k]+p[0]*R[k]+p[1]*R[3+k]+p[2]*R[6+k];
    return q;
}
inline double orient(const Point& a, const Point& b, const Point& p) {
    return (b[0]-a[0])*(p[1]-a[1])-(b[1]-a[1])*(p[0]-a[0]);
}
// The vertical height difference is affine over the clipped polygon. Testing
// the polygon vertices catches edge-edge and face-vertex contacts that a
// vertex-only height lookup misses. Also works for vertical scan triangles.
double minimum_gap(const Point& a, const Point& b, const Point& c,
                   const Point& u, const Point& v, const Point& w, double best) {
    const double det=orient(u,v,w);
    if (std::abs(det)<1.e-15) return best;
    Point poly[2][10]={{a,b,c}};
    const Point leaf[4]={u,v,w,u};
    int n=3;
    for(int k=0; k<3; ++k) {
        int size=0;
        auto& src=poly[k%2];
        auto& dst=poly[1-k%2];
        for(int i=0; i<n; ++i) {
            const auto& p=src[i];
            const auto& q=src[(i+1)%n];
            double s=orient(leaf[k],leaf[k+1],p);
            double t=orient(leaf[k],leaf[k+1],q);
            if(det<0) {s=-s;t=-t;}
            if(s>=0) dst[size++]=p;
            if((s>0 && t<0)||(s<0 && t>0)) {
                double f=s/(s-t);
                Point x;
                for(int j=0;j<3;++j) x[j]=p[j]+f*(q[j]-p[j]);
                dst[size++]=x;
            }
        }
        n=size;
        if(!n) return best;
    }
    for(int i=0;i<n;++i) {
        const Point& p=poly[1][i];
        const double f=orient(u,p,w)/det, g=orient(u,v,p)/det;
        const double h=u[2]+f*(v[2]-u[2])+g*(w[2]-u[2]);
        best=std::min(best,p[2]-h);
    }
    return best;
}
}

// Select the deepest *actual surface vertex* of the full scan, not a sparse
// representative. Use the exact same trilinear interpolant as the force law.
EXPORTED int nearest_torso_vertex(const double* scan, int n, const double* R,
    const double* center, const float* grid, const int* shape, const double* origin,
    double dx, double threshold) {
    int best=-1;
    const int ny=shape[1], nz=shape[2];
    for(int k=0;k<n;++k) {
        Point p=transform(scan+3*k,R,center);
        int i[3]; double f[3];
        bool inside=true;
        for(int d=0;d<3;++d) {
            const double x=(p[d]-origin[d])/dx;
            if(!(x>=0 && x<shape[d]-1)) {inside=false;break;}
            i[d]=int(x);f[d]=x-i[d];
        }
        if(!inside) continue;
        const float* base=grid+(i[0]*ny+i[1])*nz+i[2];
        auto plane=[&](int h){
            return (1-f[0])*((1-f[1])*base[h]+f[1]*base[h+nz])
                  + f[0]*((1-f[1])*base[h+ny*nz]+f[1]*base[h+(ny+1)*nz]);
        };
        const double dist=(1-f[2])*plane(0)+f[2]*plane(1);
        if(dist<threshold){threshold=dist;best=k;}
    }
    return best;
}

EXPORTED double blade_scan_gap(const double* scan, int n, const int* faces, int nt,
    const double* vertices, int nv, const int* blade, int nf, const int* table,
    int nx, int ny, int width, const double* top, const double* origin, double step, double limit) {
    if(n<=0 || nt<=0 || nv<=0 || nf<=0 || nx<1 || ny<1 || width<1 || !(step>0))
        return std::numeric_limits<double>::quiet_NaN();
    std::vector<int> seen(nf,-1);
    double best=limit;
    auto read=[](const double* v,int index) {const double* p=v+3*index;return Point{p[0],p[1],p[2]};};
    auto tile=[&](double value,int axis){return int(std::floor((value-origin[axis])/step));};
    for(int j=0;j<nt;++j) {
        int ia=faces[3*j],ib=faces[3*j+1],ic=faces[3*j+2];
        if(ia<0 || ib<0 || ic<0 || ia>=n || ib>=n || ic>=n) return NAN;
        const auto a=read(scan,ia),b=read(scan,ib),c=read(scan,ic);
        const double low=std::min({a[2],b[2],c[2]});
        int x0=std::max(0,tile(std::min({a[0],b[0],c[0]}),0));
        int x1=std::min(nx-1,tile(std::max({a[0],b[0],c[0]}),0));
        int y0=std::max(0,tile(std::min({a[1],b[1],c[1]}),1));
        int y1=std::min(ny-1,tile(std::max({a[1],b[1],c[1]}),1));
        for(int x=x0;x<=x1;++x) for(int y=y0;y<=y1;++y) {
            int cell=x*ny+y;
            if(low-top[cell]>=best) continue;
            for(int k=0;k<width;++k) {
                int id=table[cell*width+k];
                if(id<0) break;
                if(id>=nf) return NAN;
                if(seen[id]==j) continue;
                seen[id]=j;
                int i0=blade[id*3],i1=blade[id*3+1],i2=blade[id*3+2];
                if(i0<0 || i1<0 || i2<0 || i0>=nv || i1>=nv || i2>=nv) return NAN;
                const auto u=read(vertices,i0),v=read(vertices,i1),w=read(vertices,i2);
                if(low-std::max({u[2],v[2],w[2]})>=best) continue;
                best=minimum_gap(a,b,c,u,v,w,best);
            }
        }
    }
    return best;
}
