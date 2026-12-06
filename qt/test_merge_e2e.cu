// 端到端: 构造一个必然接触的双星, 跑若干 step 后确认合并成一个且质量守恒
#include "sim.h"
#include <cstdio>
#include <cmath>
#include <vector>

int main() {
  sim::init(1 << 16);
  int fails = 0;

  // 场景 A: 两个相距 0.02 的重天体 (半径和 ≈0.035) → 必合并
  {
    sim::clear();
    float x[2]={0.f,0.02f}, y[2]={0,0}, vx[2]={0,0}, vy[2]={0.4f,-0.4f}, m[2]={150.f,150.f};
    sim::add_bodies(x,y,vx,vy,m,2);
    double m0 = m[0]+m[1];
    // 跑 5 步 (每步前后各 merge 一次)
    for (int i=0;i<5;i++) sim::step(1.f/240.f, 0.01f, 0.03f);
    int n = sim::count();
    std::vector<float> gx(4),gy(4),gvx(4),gvy(4),gm(4);
    int gn = sim::fetch_all(gx.data(),gy.data(),gvx.data(),gvy.data(),gm.data(),4);
    double mt=0; for(int i=0;i<gn;i++) mt+=gm[i];
    bool ok = (n==1) && std::fabs(mt-m0)<1e-2;
    printf("A 双星接触: n=%d (期望1) 质量 %.2f→%.2f (期望%.0f) %s\n",
           n, m0, mt, m0, ok?"PASS":"FAIL");
    if(!ok) fails++;
  }

  // 场景 B: 两个相距 0.5 的天体 → 不应合并
  {
    sim::clear();
    float x[2]={0.f,0.5f}, y[2]={0,0}, vx[2]={0,0}, vy[2]={0.4f,-0.4f}, m[2]={150.f,150.f};
    sim::add_bodies(x,y,vx,vy,m,2);
    for (int i=0;i<5;i++) sim::step(1.f/240.f, 0.01f, 0.03f);
    int n = sim::count();
    printf("B 双星分离: n=%d (期望2) %s\n", n, n==2?"PASS":"FAIL");
    if(n!=2) fails++;
  }

  // 场景 C: 轻粒子星云不合并
  {
    sim::clear();
    const int N=500;
    std::vector<float> x(N),y(N),vx(N),vy(N),m(N);
    for(int i=0;i<N;i++){
      float a=i*0.1237f, r=0.3f+0.5f*(float)i/N;
      x[i]=r*cosf(a); y[i]=r*sinf(a);
      vx[i]=-sinf(a)*0.3f; vy[i]=cosf(a)*0.3f;
      m[i]=0.3f+0.9f*((float)(i%7))/7.f;   // 全部 < 2.0
    }
    sim::add_bodies(x.data(),y.data(),vx.data(),vy.data(),m.data(),N);
    for(int i=0;i<5;i++) sim::step(1.f/240.f, 0.01f, 0.06f);
    int n=sim::count();
    printf("C 轻粒子星云: n=%d (期望%d) %s\n", n, N, n==N?"PASS":"FAIL");
    if(n!=N) fails++;
  }

  // 场景 D: 大量重天体密集 → 合并后质量守恒
  {
    sim::clear();
    const int N=300;
    std::vector<float> x(N),y(N),vx(N),vy(N),m(N);
    unsigned rng=999u;
    auto ur=[&]{rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return (float)(rng&0xFFFFFF)/16777216.f;};
    double m0=0;
    for(int i=0;i<N;i++){
      float a=ur()*6.283185f, r=0.25f*sqrtf(ur());
      x[i]=r*cosf(a); y[i]=r*sinf(a); vx[i]=0; vy[i]=0;
      m[i]=5.f+15.f*ur(); m0+=m[i];
    }
    sim::add_bodies(x.data(),y.data(),vx.data(),vy.data(),m.data(),N);
    for(int i=0;i<3;i++) sim::step(1.f/240.f, 0.01f, 0.03f);
    int n=sim::count();
    std::vector<float> gx(N),gy(N),gvx(N),gvy(N),gm(N);
    int gn=sim::fetch_all(gx.data(),gy.data(),gvx.data(),gvy.data(),gm.data(),N);
    double mt=0; for(int i=0;i<gn;i++) mt+=gm[i];
    bool ok = std::fabs(mt-m0) < m0*1e-3;
    printf("D 密集300重: n=%d 质量 %.1f→%.1f %s\n", n, m0, mt, ok?"PASS":"FAIL");
    if(!ok) fails++;
  }

  printf("\n%s (%d 失败)\n", fails?"有失败":"全部通过", fails);
  sim::shutdown();
  return fails?1:0;
}