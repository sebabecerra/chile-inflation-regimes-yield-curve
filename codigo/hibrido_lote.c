/* Filtro híbrido (ver hibrido.py) evaluado en W vectores de parámetros a la vez (SIMD).
   gcc -O3 -march=native -ffast-math -shared -fPIC hibrido_lote.c -o hibrido_lote.so -lm */
#include <math.h>
#include <string.h>
#define W 8
#define L for (int l = 0; l < W; l++)
typedef double v[W] __attribute__((aligned(64)));

static void lote(const double *th /* p x W */, int nd, int bloque, int T, const double *mu, const double *Phi,
                 const double *R, const double *IKP, const double *ys, const double *S, const double *peso, double *out)
{
    static __thread v C[6][6], Om[6][6], P[6][6], PF[6][6], F[6][6], Lc[6][6], Li[6][6], G[6][6], PG[6][6], Sig[6][6], x[6], xn[6], w[6], u[6], di[6], d[6];
    v a, b, h, ll, q, s, rho; int k = 0;
    memset(C, 0, sizeof C); memset(Lc, 0, sizeof Lc); memset(Li, 0, sizeof Li);
    for (int i = 0; i < 6; i++) for (int j = 0; j <= i; j++, k++) L C[i][j][l] = i == j ? exp(th[k*W+l]) : th[k*W+l];
    for (int i = 0; i < 6; i++) for (int j = 0; j <= i; j++) { L s[l] = 0; for (int m = 0; m <= j; m++) L s[l] += C[i][m][l]*C[j][m][l]; L Om[i][j][l] = Om[j][i][l] = s[l]; }
    L { rho[l] = 0.999/(1+exp(-th[21*W+l])); a[l] = rho[l]/(1+exp(-th[22*W+l])); b[l] = rho[l]-a[l]; h[l] = 1; ll[l] = 0; }
    for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) { L s[l] = 0;
        for (int m = 0; m < 36; m++) L s[l] += IKP[(i*6+j)*36+m]*Om[m/6][m%6][l]; L P[i][j][l] = s[l]; }
    for (int i = 0; i < 6; i++) L x[i][l] = mu[i];
    for (int t = 0; t < T; t++) {
        if (t) {
            if (bloque) L { double e1 = exp(th[23*W+l]*S[t*(1)]/2), e2 = exp(th[24*W+l]*S[t]/2); for (int i = 0; i < 6; i++) d[i][l] = i < 3 ? e1 : e2; }
            else { L s[l] = 0; for (int j = 0; j < nd; j++) if (S[t*nd+j] != 0) L s[l] += th[(23+j)*W+l]*S[t*nd+j];
                   L s[l] = nd ? exp(s[l]/2) : 1; for (int i = 0; i < 6; i++) L d[i][l] = s[l]; }
            for (int i = 0; i < 6; i++) { L xn[i][l] = mu[i]; for (int j = 0; j < 6; j++) L xn[i][l] += Phi[i*6+j]*(x[j][l]-mu[j]); }
            for (int i = 0; i < 6; i++) L x[i][l] = xn[i][l];
            for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) { L s[l] = 0; for (int m = 0; m < 6; m++) L s[l] += Phi[i*6+m]*P[m][j][l]; L PF[i][j][l] = s[l]; }
            for (int i = 0; i < 6; i++) for (int j = 0; j <= i; j++) {
                L s[l] = 0; for (int m = 0; m < 6; m++) L s[l] += PF[i][m][l]*Phi[j*6+m];
                L Sig[i][j][l] = Sig[j][i][l] = h[l]*Om[i][j][l]*d[i][l]*d[j][l];
                L P[i][j][l] = P[j][i][l] = s[l]+Sig[i][j][l]; }
        }
        for (int i = 0; i < 6; i++) for (int j = 0; j <= i; j++) L F[i][j][l] = P[i][j][l]+R[i*6+j];
        for (int i = 0; i < 6; i++) for (int j = 0; j <= i; j++) {
            L s[l] = F[i][j][l]; for (int m = 0; m < j; m++) L s[l] -= Lc[i][m][l]*Lc[j][m][l];
            if (i == j) L { Lc[i][i][l] = sqrt(s[l]); di[i][l] = 1/Lc[i][i][l]; } else L Lc[i][j][l] = s[l]*di[j][l]; }
        for (int j = 0; j < 6; j++) { L Li[j][j][l] = di[j][l];
            for (int i = j+1; i < 6; i++) { L s[l] = 0; for (int m = j; m < i; m++) L s[l] -= Lc[i][m][l]*Li[m][j][l]; L Li[i][j][l] = s[l]*di[i][l]; } }
        for (int i = 0; i < 6; i++) for (int j = 0; j <= i; j++) { L s[l] = 0; for (int m = i; m < 6; m++) L s[l] += Li[m][i][l]*Li[m][j][l]; L G[i][j][l] = G[j][i][l] = s[l]; }
        for (int i = 0; i < 6; i++) L u[i][l] = ys[t*6+i]-x[i][l];
        for (int i = 0; i < 6; i++) { L w[i][l] = 0; for (int j = 0; j < 6; j++) L w[i][l] += G[i][j][l]*u[j][l]; }
        L s[l] = 0; for (int i = 0; i < 6; i++) L s[l] += u[i][l]*w[i][l];
        L rho[l] = 1; for (int i = 0; i < 6; i++) L rho[l] *= Lc[i][i][l];
        L ll[l] -= peso[t]*0.5*(6*1.8378770664093453+2*log(rho[l])+s[l]);
        for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) L x[i][l] += P[i][j][l]*w[j][l];
        for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) { L s[l] = 0; for (int m = 0; m < 6; m++) L s[l] += P[i][m][l]*G[m][j][l]; L PG[i][j][l] = s[l]; }
        for (int i = 0; i < 6; i++) for (int j = 0; j <= i; j++) { L s[l] = P[i][j][l]; for (int m = 0; m < 6; m++) L s[l] -= PG[i][m][l]*P[m][j][l]; L F[i][j][l] = s[l]; }
        for (int i = 0; i < 6; i++) for (int j = 0; j <= i; j++) L P[i][j][l] = P[j][i][l] = F[i][j][l];
        if (t) { L q[l] = 0; for (int i = 0; i < 6; i++) for (int j = 0; j < 6; j++) L q[l] += (w[i][l]*w[j][l]-G[i][j][l])*Sig[i][j][l];
            L h[l] = (1-a[l]-b[l])+a[l]*h[l]*(1+q[l]/6)+b[l]*h[l]; }
    }
    L out[l] = ll[l];
}

/* f y gradiente por diferencias centrales; devuelve log-verosimilitud en g[p] */
void fg(const double *th, int p, double hh, int nd, int bloque, int T, const double *mu, const double *Phi, const double *R,
        const double *IKP, const double *ys, const double *S, const double *peso, double *g)
{
    double B[64*W] __attribute__((aligned(64))), o[W], r[200]; int n = 2*p+1;
    for (int i0 = 0; i0 < n; i0 += W) {
        for (int l = 0; l < W; l++) { int e = i0+l < n ? i0+l : 0;
            for (int k = 0; k < p; k++) B[k*W+l] = th[k];
            if (e) { int k = (e-1)/2; B[k*W+l] += (e-1)%2 ? -hh : hh; } }
        lote(B, nd, bloque, T, mu, Phi, R, IKP, ys, S, peso, o);
        for (int l = 0; l < W && i0+l < n; l++) r[i0+l] = o[l];
    }
    for (int k = 0; k < p; k++) g[k] = (r[1+2*k]-r[2+2*k])/(2*hh);
    g[p] = r[0];
}
