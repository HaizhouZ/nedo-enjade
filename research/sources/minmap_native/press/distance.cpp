#include <Eigen/Geometry>
#include <algorithm>
#include <vector>
#include <cmath>
using V=Eigen::Vector3d;
inline double point(const V&p,const V&a,const V&b,const V&c){
 V ab=b-a,ac=c-a,ap=p-a;
 double x=ab.dot(ap),y=ac.dot(ap);
 if(x<=0 && y<=0)return ap.squaredNorm();
 V bp=p-b;double u=ab.dot(bp),v=ac.dot(bp);
 if(u>=0 && v<=u)return bp.squaredNorm();
 double vc=x*v-u*y;
 if(vc<=0 && x>=0 && u<=0)return (ap-ab*(x/(x-u))).squaredNorm();
 V cp=p-c;double w=ab.dot(cp),z=ac.dot(cp);
 if(z>=0 && w<=z)return cp.squaredNorm();
 double vb=w*y-x*z;
 if(vb<=0 && y>=0 && z<=0)return (ap-ac*(y/(y-z))).squaredNorm();
 double va=u*z-w*v;
 if(va<=0 && (v-u)>=0 && (w-z)>=0)return (bp-(c-b)*((v-u)/(v-u+w-z))).squaredNorm();
 V n=ab.cross(ac);double q=ap.dot(n);return q*q/n.squaredNorm();
}
struct Face{V p[3],e[3],lo,hi,normal;double len[3];int ids[3],layer;};
struct Node{V lo,hi;int begin,end,child;};
struct Tree{
 std::vector<Face> f;
 std::vector<Node> nodes;
 double d[3]={.0016,.0016,.0011};
 double d2[3]={.0016*.0016,.0016*.0016,.0011*.0011};
 int hits[3]={};
 static bool close(const V&a,const V&b,const V&c,const V&d,double limit){
  for(int i=0;i<3;i++)if(a[i]>d[i]+limit||c[i]>b[i]+limit)return false;
  return true;
 }
 void build(int k,int i,int j){
  auto &n=nodes[k];n.begin=i;n.end=j;n.child=-1;n.lo=f[i].lo;n.hi=f[i].hi;
  for(int l=i+1;l<j;l++){n.lo=n.lo.cwiseMin(f[l].lo);n.hi=n.hi.cwiseMax(f[l].hi);}
  if(j-i<=6)return;
  int ax;(n.hi-n.lo).maxCoeff(&ax);int m=(i+j)/2;
  std::nth_element(f.begin()+i,f.begin()+m,f.begin()+j,[ax](const Face&a,const Face&b){return a.lo[ax]+a.hi[ax]<b.lo[ax]+b.hi[ax];});
  int c=n.child=nodes.size();nodes.resize(c+2);build(c,i,m);build(c+1,m,j);
 }
 bool intersect(const Face&a,const Face&b){
  for(int i=0;i<3;i++){
   V p=a.p[i]-b.p[0],q=a.p[(i+1)%3]-b.p[0];
   double u=b.normal.dot(p),v=b.normal.dot(q);
   if(u*v>=0)continue;
   V h=(u*q-v*p)/(u-v);
   double x=h.cross(-b.e[2]).dot(b.normal),y=b.e[0].cross(h).dot(b.normal);
   if(x>0 && y>0 && x+y<b.normal.squaredNorm())return true;
  }
  return false;
 }
 void pair(const Face&a,const Face&b){
  if(a.layer==5 && b.layer==5)return;
  int k=a.layer==b.layer?0:(a.layer==5||b.layer==5?2:1);
  if(!close(a.lo,a.hi,b.lo,b.hi,d[k]))return;
  if(!k) for(int x:a.ids)for(int y:b.ids)if(x==y)return;
  if(close(a.lo,a.hi,b.lo,b.hi,0.)&&(intersect(a,b)||intersect(b,a))){hits[k]++;d[k]=d2[k]=0.;return;}
  double best=d2[k];if(!best)return;
  for(int i=0;i<3;i++){
   best=std::min(best,point(a.p[i],b.p[0],b.p[1],b.p[2]));
   best=std::min(best,point(b.p[i],a.p[0],a.p[1],a.p[2]));
   for(int j=0;j<3;j++){
    V w=a.p[i]-b.p[j];double A=a.len[i],B=a.e[i].dot(b.e[j]),C=b.len[j];
    double det=A*C-B*B;if(det<=1e-15*A*C)continue;
    double X=a.e[i].dot(w),Y=b.e[j].dot(w);
    double s=B*Y-C*X,t=A*Y-B*X;
    if(s>0&&t>0&&s<det&&t<det)best=std::min(best,(w+a.e[i]*(s/det)-b.e[j]*(t/det)).squaredNorm());
   }
  }
  if(best<d2[k]){d2[k]=best;d[k]=std::sqrt(best);}
 }
 void find(int i,int k){
  auto &a=f[i];auto &n=nodes[k];
  if(n.end<=i+1||!close(a.lo,a.hi,n.lo,n.hi,.0016))return;
  if(n.child>=0){find(i,n.child);find(i,n.child+1);}
  else for(int j=std::max(i+1,n.begin);j<n.end;j++)pair(a,f[j]);
 }
};
extern "C" void compute(float* p,int* ind,int count,double*out){
 Tree t;t.f.resize(count);t.nodes.reserve(2*count);
 for(auto &a:t.f){
  for(int i=0;i<3;i++){int j=a.ids[i]=*ind++;a.p[i]=Eigen::Map<Eigen::Vector3f>(p+3*j).cast<double>();}
  a.lo=a.hi=a.p[0];
  for(int i=0;i<3;i++){
   a.e[i]=a.p[(i+1)%3]-a.p[i];a.len[i]=a.e[i].squaredNorm();
   a.lo=a.lo.cwiseMin(a.p[i]);a.hi=a.hi.cwiseMax(a.p[i]);
  }
  a.normal=a.e[0].cross(-a.e[2]);a.layer=(a.ids[0]>=2500?5:a.ids[0]/625);
 }
 t.nodes.resize(1);t.build(0,0,count);
 for(int i=0;i<count;i++)t.find(i,0);
 for(int k=0;k<3;k++){out[k]=t.d[k];out[k+3]=t.hits[k];}
}
