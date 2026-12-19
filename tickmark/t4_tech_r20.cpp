// Single-output, finite, unweighted T4 ExtraTrees kernel. Pinned to the sklearn 1.9
// random-split traversal. sklearn owns validation, RNG per estimator, tree storage and inference.
#include <algorithm>
#include <cstdint>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>
#include <immintrin.h>
#include <intrin.h>

#pragma fp_contract(off)

namespace {
struct Node {
    int64_t left, right, feature;
    double threshold, impurity;
    int64_t count;
    double weight;
    uint8_t missing, spare[7];
};
static_assert(sizeof(Node) == 64);

struct Cut {
    int col = -1, at = 0;
    double value = 0., merit = -DBL_MAX;
};

inline double sq(double v) { return v * v; }
// RegressionCriterion forms the raw moment and proxy by multiplication,
// but the variance subtraction uses the CRT pow(x, 2.0). Those operations
// differ by one ULP for some means. Prevent reduction to x*x by the compiler.
inline double mean_square(double v) {
    volatile double exponent=2.0;
    return std::pow(v,exponent);
}
inline float down(double t) {
    float c = static_cast<float>(t);
    return c > t ? std::nextafterf(c, -INFINITY) : c;
}

// A two-ended swap partition leaves original left positions intact. Pair the
// misplaced rows from opposite ends. Each right-hand run rotates by one.
// Preserve that exact order, including the final run of right-hand rows.
int rearrange(int *s, const float *v, int n, double threshold, uint32_t *mask) {
    if (n < 64) {
        int a = 0, b = n;
        // v is temporary; avoid writing the row brought up from the far end twice.
        while (a < b) {
            if (v[a] <= threshold) { ++a; continue; }
            int carry = s[a];
            do {
                --b;
                std::swap(carry, s[b]);
            } while (b > a && v[b] > threshold);
            if (a < b) s[a++] = carry;
        }
        return b;
    }
    const float cut = down(threshold);
    __m256 c = _mm256_set1_ps(cut);
    int k = 0, pos = 0;
    for (; pos+32<=n; pos+=32) {
        uint32_t bits = 0;
        for (int off=0; off<32; off+=8) {
            __m256 value = _mm256_loadu_ps(v+pos+off);
            uint32_t m = _mm256_movemask_ps(_mm256_cmp_ps(value, c, _CMP_LE_OQ));
            bits |= m << off;
        }
        mask[pos/32] = bits;
        k += int(__popcnt(bits));
    }
    if (pos < n) {
        uint32_t bits = 0;
        for (int i=pos; i<n; ++i) bits |= uint32_t(v[i]<=cut) << (i-pos);
        mask[pos/32] = bits;
        k += int(__popcnt(bits));
    }
    if (k == n) return k;
    const int saved = s[k];
    int place = k, a = 0, b = (n-1)/32;
    uint32_t lo = ~mask[a], hi = mask[b];
    for (;;) {
        while (!lo && (a+1)*32 < k) lo = ~mask[++a];
        if (!lo) break;
        unsigned long first, last;
        _BitScanForward(&first, lo);
        int i = 32*a + int(first);
        if (i >= k) break;
        lo &= lo-1;
        while (!hi && b*32 > k) hi = mask[--b];
        if (!_BitScanReverse(&last, hi)) return -1;
        int j = b*32 + int(last);
        if (j < k || j >= n) return -1;
        hi ^= uint32_t(1) << last;
        int take = j == k ? saved : s[j];
        s[place] = s[i];
        s[i] = take;
        place = j;
    }
    if (place != k) s[place] = saved;
    int head = s[k];
    std::memmove(s+k, s+k+1, sizeof(int)*(n-k-1));
    s[n-1] = head;
    return k;
}

struct Builder {
    const float *x;
    const double *y;
    int rows, cols;
    uint32_t rng;
    Node *nodes;
    double *values;
    int used=0, depth=0;
    int features[64]{}, fixed[64]{};
    std::vector<int> ids;
    std::vector<float> tmp;
    std::vector<uint32_t> masks;

    uint32_t draw() {
        if (!rng) rng=1;
        rng ^= rng<<13; rng ^= rng>>17; rng ^= rng<<5;
        return rng & 0x7fffffffu;
    }

    // One gather into a reusable scratch column, with simultaneous extrema.
    void scan(int col, const int *s, int n, float &lo, float &hi) {
        const float *src=x+size_t(col)*rows;
        lo=hi=src[s[0]];
        __m256 a = _mm256_set1_ps(lo), b = a;
        int i=0;
        for (; i+8<=n; i+=8) {
            __m256i at = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s+i));
            __m256 f = _mm256_i32gather_ps(src,at,4);
            a = _mm256_min_ps(a,f); b = _mm256_max_ps(b,f);
            _mm256_storeu_ps(tmp.data()+i,f);
        }
        float p[8], q[8];
        _mm256_storeu_ps(p,a); _mm256_storeu_ps(q,b);
        for (int j=0;j<8;++j) {
            if (p[j]<lo) lo=p[j];
            if (q[j]>hi) hi=q[j];
        }
        for (; i<n; ++i) {
            float f = tmp[i] = src[s[i]];
            if (f<lo) lo=f;
            if (f>hi) hi=f;
        }
        if (lo==0.f || hi==0.f) {
            for (int j=0;j<n;++j) if (tmp[j]==0.f) {
                if (lo==0.f) lo=tmp[j];
                if (hi==0.f) hi=tmp[j];
                break;
            }
        }
    }

    double left_sum(const int *s, int k, int n, double total) const {
        if (k<=n-k) {
            double out=0.;
            for (int i=0;i<k;++i) out+=y[s[i]];
            return out;
        }
        for (int i=n;i>k;) total-=y[s[--i]];
        return total;
    }

    int node(int *s, int n, int level, int known, double impurity) {
        if (n<1 || used>=127) throw 1;
        const int self=used++;
        depth=std::max(depth,level);
        double sum=0., squares=0.;
        for (int i=0; i<n; ++i) {
            const double z=y[s[i]];
            sum+=z;
            squares+=z*z;
        }
        double mean=sum/n;
        if (!level) impurity=squares/n-mean_square(mean);
        Node &out=nodes[self];
        out={-1,-1,-2,-2.,impurity,n,double(n),0,{}};
        values[self]=mean;
        if (level==6 || n<32 || impurity<=DBL_EPSILON) return self;

        int top=cols, drawn=0, found=0, last=-1;
        Cut best;
        while (top>known+found) {
            int index=drawn+int(draw()%unsigned(top-found-drawn));
            if (index<known) {
                std::swap(features[drawn],features[index]);
                ++drawn;
                continue;
            }
            index+=found;
            int col=last=features[index];
            float lo,hi;
            scan(col,s,n,lo,hi);
            if (hi<=lo+1.e-7f) {
                std::swap(features[index],features[known+found]);
                ++found;
                continue;
            }
            --top;
            std::swap(features[index],features[top]);
            double cut=(double(hi)-double(lo))*double(draw())/2147483647.0+double(lo);
            if (cut==hi) cut=lo;
            int k=rearrange(s,tmp.data(),n,cut,masks.data());
            if (k<0) throw 2;
            if (k<16 || n-k<16) continue;
            const double left=left_sum(s,k,n,sum);
            const double merit=sq(left)/k + sq(sum-left)/(n-k);
            if (merit>best.merit) best={col,k,cut,merit};
        }
        std::copy_n(fixed,known,features);
        std::copy_n(features+known,found,fixed+known);
        if (best.col<0) return self;
        const int k=best.at;
        if (last!=best.col) {
            const float *src=x+size_t(best.col)*rows;
            int i=0,j=n;
            while (i<j) {
                if (src[s[i]]<=best.value) ++i;
                else { --j; std::swap(s[i],s[j]); }
            }
            if (j!=k) throw 3;
        }
        const double left=left_sum(s,k,n,sum);
        double xx=0.;
        for (int i=0;i<k;++i) xx+=sq(y[s[i]]);
        const double loss_l=xx/k-mean_square(left/k);
        const double loss_r=(squares-xx)/(n-k)-mean_square((sum-left)/(n-k));
        const double gain=(double(n)/rows)*(impurity-(double(n-k)/n*loss_r)-(double(k)/n*loss_l));
        if (gain+DBL_EPSILON<0.) return self;
        out.feature=best.col;
        out.threshold=best.value;
        out.missing=uint8_t(k>n-k);
        out.left=node(s,k,level+1,known+found,loss_l);
        out.right=node(s+k,n-k,level+1,known+found,loss_r);
        return self;
    }
};
}

extern "C" __declspec(dllexport)
int t4_build(const float *x, const double *y, int n, int d, uint32_t seed,
             Node *out, double *pred, int *depth) noexcept {
    if (!x || !y || !out || !pred || !depth || n<=0 || n>65536 || d<=0 || d>64) return -1;
    try {
        Builder b{x,y,n,d,seed,out,pred};
        b.ids.resize(n);
        b.tmp.resize(n);
        b.masks.resize((n+31)/32);
        std::iota(b.ids.begin(),b.ids.end(),0);
        std::iota(b.features,b.features+d,0);
        b.node(b.ids.data(),n,0,0,0.);
        *depth=b.depth;
        return b.used;
    } catch (...) { return -2; }
}

// The same compiled primitive is checked directly against the scalar traversal.
extern "C" __declspec(dllexport)
int t4_partition(int *s, const float *v, int n, double t) noexcept {
    if (!s || !v || n<1 || n>65536) return -1;
    try {
        std::vector<uint32_t> scratch((n+31)/32);
        return rearrange(s,v,n,t,scratch.data());
    } catch (...) { return -2; }
}
