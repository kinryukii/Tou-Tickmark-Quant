// Specialized exact split traversal for numeric 14-column shards. Compiled with
// the checked r20 template so all target sums, seed draws and tie rules stay unchanged.
// Each misplaced left value L is replaced by a good right value R, in reverse order.
// Before the final one-place rotation, the misplaced right slots in ascending
// order hold [original boundary, reversed(L[1:])]. Last output is L[0].
int rearrange(int *s, const float *v, int n, double threshold, uint32_t *scratch) {
    if (n<384) return reference(s,v,n,threshold,scratch);
    const float cut=down(threshold);
    const __m512 t=_mm512_set1_ps(cut);
    const __m512i rev=_mm512_set_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    int k=0,i=0;
    for (; i+16<=n; i+=16)
        k+=int(__popcnt(_mm512_cmp_ps_mask(_mm512_loadu_ps(v+i),t,_CMP_LE_OQ)));
    for (; i<n; ++i) k+=v[i]<=cut;
    if (k==n) return k;
    int *wrong=reinterpret_cast<int*>(scratch);
    wrong[0]=s[k];
    int m=0;
    for (i=k; i>=16; i-=16) {
        const __m512 vals=_mm512_permutexvar_ps(rev,_mm512_loadu_ps(v+i-16));
        const __mmask16 bad=_mm512_cmp_ps_mask(vals,t,_CMP_GT_OQ);
        const __m512i loc=_mm512_permutexvar_epi32(rev,_mm512_loadu_si512(s+i-16));
        _mm512_mask_compressstoreu_epi32(wrong+1+m,bad,loc);
        m+=int(__popcnt(bad));
    }
    for (; i>0; --i) if(v[i-1]>cut) wrong[++m]=s[i-1];
    if (!m) {
        std::memmove(s+k,s+k+1,sizeof(int)*(n-k-1));
        s[n-1]=wrong[0];
        return k;
    }
    int *good=wrong+1+m;
    int count=0;
    if (v[k]<=cut) good[count++]=s[k];
    for (i=k+1; i+16<=n; i+=16) {
        const __m512 vals=_mm512_loadu_ps(v+i);
        const __mmask16 ok=_mm512_cmp_ps_mask(vals,t,_CMP_LE_OQ);
        const __m512i loc=_mm512_loadu_si512(s+i);
        _mm512_mask_compressstoreu_epi32(good+count,ok,loc);
        _mm512_storeu_si512(s+i-1,_mm512_mask_expandloadu_epi32(loc,ok,wrong+count));
        count+=int(__popcnt(ok));
    }
    for (; i<n; ++i) {
        if (v[i]<=cut) {
            good[count]=s[i];
            s[i-1]=wrong[count++];
        } else s[i-1]=s[i];
    }
    if (count!=m) return -1;
    s[n-1]=wrong[m];
    count=0;
    for (i=k; i>=16; i-=16) {
        const __m512 vals=_mm512_permutexvar_ps(rev,_mm512_loadu_ps(v+i-16));
        const __mmask16 bad=_mm512_cmp_ps_mask(vals,t,_CMP_GT_OQ);
        const __m512i loc=_mm512_permutexvar_epi32(rev,_mm512_loadu_si512(s+i-16));
        const __m512i replaced=_mm512_mask_expandloadu_epi32(loc,bad,good+count);
        _mm512_storeu_si512(s+i-16,_mm512_permutexvar_epi32(rev,replaced));
        count+=int(__popcnt(bad));
    }
    for (; i>0; --i) if(v[i-1]>cut) s[i-1]=good[count++];
    return count==m?k:-1;
}
