#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>
using D=__m256d;
static inline D half4(const uint16_t *p) {
    return _mm256_cvtps_pd(_mm_cvtph_ps(_mm_loadl_epi64((const __m128i*)p)));
}
static inline double total(D x) {
    alignas(32) double t[4];
    _mm256_store_pd(t,x);
    return (t[0]+t[2])+(t[1]+t[3]);
}
template<int B> static inline void group(const double*x,const uint16_t*w,double*y,int n,int k) {
    D a[B],b[B];
    for(int j=0;j<B;++j)a[j]=b[j]=_mm256_setzero_pd();
    for(int r=0;r<k;r+=4) {
        D p=half4(w+r),q=half4(w+k+r);
        for(int j=0;j<B;++j) {
            D z=_mm256_loadu_pd(x+j*k+r);
            a[j]=_mm256_add_pd(a[j],_mm256_mul_pd(p,z));
            b[j]=_mm256_add_pd(b[j],_mm256_mul_pd(q,z));
        }
    }
    for(int j=0;j<B;++j){y[j*n]=total(a[j]);y[j*n+1]=total(b[j]);}
}
extern "C" void dense(const double*x,const uint16_t*w,double*y,int m,int n,int k) {
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i+=2) {
        int r=0;
        for(;r+4<=m;r+=4)group<4>(x+r*k,w+(size_t)i*k,y+r*n+i,n,k);
        for(;r<m;++r)group<1>(x+r*k,w+(size_t)i*k,y+r*n+i,n,k);
    }
}
// S is indexed by key coordinate then value coordinate. No reduction across threads.
extern "C" void recurrent(const double*q,const double*k,const double*v,const double*decay,
                          const double*beta,double*y,double*S,int m) {
    #pragma omp parallel for schedule(static)
    for(int h=0;h<32;++h) {
        double *s=S+h*128*128;
        for(int t=0;t<m;++t) {
            int row=t*32+h,off=row*128;
            double e[128]={},a[128]={};
            for(int u=0;u<128;++u) {
                #pragma omp simd
                for(int j=0;j<128;++j) {
                    double &p=s[128*u+j];
                    p*=decay[row];
                    e[j]+=p*k[off+u];
                }
            }
            for(int j=0;j<128;++j)e[j]=beta[row]*(v[off+j]-e[j]);
            for(int u=0;u<128;++u) {
                #pragma omp simd
                for(int j=0;j<128;++j) {
                    double &p=s[128*u+j];
                    p+=k[off+u]*e[j];
                    a[j]+=p*q[off+u];
                }
            }
            for(int j=0;j<128;++j)y[off+j]=a[j]/std::sqrt(128.);
        }
    }
}
static inline double dot(const double*x,const double*y,int k) {
    D d=_mm256_setzero_pd();
    for(int i=0;i<k;i+=4)d=_mm256_add_pd(d,_mm256_mul_pd(_mm256_loadu_pd(x+i),_mm256_loadu_pd(y+i)));
    return total(d);
}
extern "C" void attention(const double*q,const double*k,const double*v,const double*query,
                           const double*pool,double*out,int m,int start) {
    #pragma omp parallel for schedule(dynamic,1)
    for(int t=start;t<m;++t) {
        const int n=(t+1)/4;
        std::vector<int> chosen(n);
        for(int i=0;i<n;++i)chosen[i]=i;
        if(n>512) {
            std::vector<double> scores(n,0);
            for(int i=0;i<n;++i)for(int j=0;j<4;++j)
                scores[i]+=std::max(0.,dot(query+(t*4+j)*128,pool+i*128,128));
            std::stable_sort(chosen.begin(),chosen.end(),[&](int a,int b){return scores[a]>scores[b];});
            chosen.resize(512);
            std::sort(chosen.begin(),chosen.end());
        }
        std::vector<int> rows;
        for(int i:chosen)for(int j=0;j<4;++j)rows.push_back(4*i+j);
        for(int j=4*n;j<=t;++j)rows.push_back(j);
        std::vector<double> logits(rows.size());
        for(int h=0;h<16;++h) {
            int offset=((t-start)*16+h)*256;
            for(size_t i=0;i<rows.size();++i)
                logits[i]=dot(q+offset,k+(rows[i]*2+h/8)*256,256)/16.;
            const double hi=*std::max_element(logits.begin(),logits.end());
            double den=0;
            for(double &z:logits){z=std::exp(z-hi);den+=z;}
            double *dst=out+offset;
            std::fill(dst,dst+256,0.);
            for(size_t i=0;i<rows.size();++i) {
                const double p=logits[i]/den;
                const double *src=v+(rows[i]*2+h/8)*256;
                #pragma omp simd
                for(int j=0;j<256;++j)dst[j]+=p*src[j];
            }
        }
    }
}
extern "C" void router(const double*x,const float*w,double*y,int m,int n,int k) {
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;++i)for(int j=0;j<m;++j) {
        D sum=_mm256_setzero_pd();
        for(int r=0;r<k;r+=4) {
            D b=_mm256_cvtps_pd(_mm_loadu_ps(w+i*k+r));
            sum=_mm256_add_pd(sum,_mm256_mul_pd(b,_mm256_loadu_pd(x+j*k+r)));
        }
        y[j*n+i]=total(sum);
    }
}
