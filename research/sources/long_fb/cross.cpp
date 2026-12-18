#include <Eigen/Geometry>
#include <vector>
#include <algorithm>
using namespace Eigen;
using V=Vector3d;
using Box=AlignedBox<double,3>;
struct Tri{V p[3];int id[3];int layer;Box b;};
struct Node{Box b;int l,r,child=-1;};
struct Tree{
 std::vector<Tri> t;
 std::vector<Node> nodes;
 void build(int k,int l,int r){
  Node &n=nodes[k];n.l=l;n.r=r;
  for(int i=l;i<r;i++)n.b.extend(t[i].b);
  if(r-l<=6)return;
  int d;n.b.sizes().maxCoeff(&d);int m=(l+r)/2;
  std::nth_element(t.begin()+l,t.begin()+m,t.begin()+r,[d](const Tri&a,const Tri&b){return a.b.center()[d]<b.b.center()[d];});
  int c=n.child=nodes.size();nodes.resize(c+2);build(c,l,m);build(c+1,m,r);
 }
 bool hit(const Tri&a,const Tri&b){
  V e=b.p[1]-b.p[0],f=b.p[2]-b.p[0],normal=e.cross(f);
  for(int i=0;i<3;i++){
   V p=a.p[i]-b.p[0],q=a.p[(i+1)%3]-b.p[0];
   double u=normal.dot(p),v=normal.dot(q);
   if(u*v>=0)continue;
   V h=(u*q-v*p)/(u-v);
   double l=h.cross(f).dot(normal),r=e.cross(h).dot(normal);
   if(l>0&&r>0&&l+r<normal.squaredNorm())return true;
  }
  return false;
 }
 void find(int i,int k,int*out){
  auto &a=t[i];auto &n=nodes[k];if(n.r<=i+1||!a.b.intersects(n.b))return;
  if(n.child!=-1){find(i,n.child,out);find(i,n.child+1,out);return;}
  for(int j=std::max(i+1,n.l);j<n.r;j++){
   auto &b=t[j];if((a.layer==5&&b.layer==5)||!a.b.intersects(b.b))continue;
   bool adj=false;for(int x:a.id)for(int y:b.id)adj|=x==y;
   if(!adj&&(hit(a,b)||hit(b,a)))out[a.layer==b.layer?0:std::max(a.layer,b.layer)==5?2:1]++;
  }
 }
};
extern "C" void check(float* p,int* f,int count,int* out){
 Tree tree;tree.t.resize(count);
 for(auto &a:tree.t){
  for(int i=0;i<3;i++){int x=a.id[i]=*f++;a.p[i]=Map<Vector3f>(p+x*3).cast<double>();a.b.extend(a.p[i]);}
  a.layer=std::min(5,a.id[0]/2601);
 }
 tree.nodes.resize(1);tree.build(0,0,count);
 for(int i=0;i<count;i++)tree.find(i,0,out);
}
