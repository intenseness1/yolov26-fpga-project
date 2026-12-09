#ifndef C3K2_LAYER_H
#define C3K2_LAYER_H
 
// Templated C3k2: ONE source for every C3k2 layer of the model.
//
//   C3k2Layer<H, W, C1, CH, C2, N, INNER>
//     H, W   feature-map size          C1, C2  in / out channels
//     CH     c = int(C2 * e)           N       number of inner blocks (repeats * depth)
//     INNER  0 = plain Bottleneck (c3k=False)    1 = C3k (c3k=True)
//            2 = Bottleneck + PSABlock attention (attn=True)
//
// Each distinct parameter set is a separate C++ type with its own arrays and offsets, so a
// top level can call different layers with different shapes:
//     using L4 = C3k2Layer<40, 40, 64, 32, 128, 1, 0>;
//     L4::run(in, out, q4);
// C2PSA (layer 10) has a different outer structure and is not covered.
#include "c3k2_attn.h"
#include "c3k2_common.h"
 
// ---------------------------------------------------------------------------------
// Where each conv's weights / parameters sit in the engine's packed arrays.
//   cv1, cv2 first; then, for a C3k, three 1x1 convs per block (k1, k2, k3).
// ---------------------------------------------------------------------------------
template<int H, int W, int C1, int CH, int C2, int N, int INNER>
struct C3k2Layout {
    static constexpr int HC  = CH / 2;
    static constexpr int CAT = (2 + N) * CH;
 
    static constexpr uint32_t CV1_W_OFF = 0;
    static constexpr uint32_t CV2_W_OFF = CV1_W_OFF + weight_words(C1, 2 * CH);
    static constexpr uint32_t CV_W_END  = CV2_W_OFF + weight_words(CAT, C2);
    static constexpr uint32_t CV1_P_OFF = 0;
    static constexpr uint32_t CV2_P_OFF = CV1_P_OFF + 2 * CH;
    static constexpr uint32_t CV_P_END  = CV2_P_OFF + C2;
 
    // k1: CH -> HC (Bottleneck branch)   k2: CH -> HC (skip branch)   k3: CH -> CH (after concat)
    static constexpr uint32_t K_W_BLOCK = INNER == 1 ? 2 * weight_words(CH, HC) + weight_words(CH, CH) : 0;
    static constexpr uint32_t K_P_BLOCK = INNER == 1 ? 2 * HC + CH : 0;
 
    // Attention geometry (Ultralytics: num_heads = max(c // 64, 1), attn_ratio 0.5)
    static constexpr int NH   = (CH / 64 > 1) ? CH / 64 : 1;
    static constexpr int HD   = CH / NH;
    static constexpr int KD   = HD / 2;                 // int(head_dim * 0.5)
    static constexpr int HQKV = CH + 2 * NH * KD;       // qkv output channels
    // INNER == 2 adds four 1x1 convs per block: qkv (CH->HQKV), proj (CH->CH), ffn1 (CH->2CH), ffn2 (2CH->CH)
    static constexpr uint32_t A_W_BLOCK = INNER == 2 ? weight_words(CH, HQKV) + weight_words(CH, CH) +
                                                       weight_words(CH, 2 * CH) + weight_words(2 * CH, CH) : 0;
    static constexpr uint32_t A_P_BLOCK = INNER == 2 ? HQKV + CH + 2 * CH + CH : 0;
 
    static constexpr uint32_t W_TOTAL   = CV_W_END + N * (K_W_BLOCK + A_W_BLOCK);
    static constexpr uint32_t P_TOTAL   = CV_P_END + N * (K_P_BLOCK + A_P_BLOCK);
 
    static constexpr uint32_t k1_w(int n) { return CV_W_END + n * K_W_BLOCK; }
    static constexpr uint32_t k2_w(int n) { return k1_w(n) + weight_words(CH, HC); }
    static constexpr uint32_t k3_w(int n) { return k2_w(n) + weight_words(CH, HC); }
    static constexpr uint32_t k1_p(int n) { return CV_P_END + n * K_P_BLOCK; }
    static constexpr uint32_t k2_p(int n) { return k1_p(n) + HC; }
    static constexpr uint32_t k3_p(int n) { return k2_p(n) + HC; }
 
    static constexpr uint32_t qkv_w(int n)  { return CV_W_END + n * A_W_BLOCK; }
    static constexpr uint32_t proj_w(int n) { return qkv_w(n) + weight_words(CH, HQKV); }
    static constexpr uint32_t ffn1_w(int n) { return proj_w(n) + weight_words(CH, CH); }
    static constexpr uint32_t ffn2_w(int n) { return ffn1_w(n) + weight_words(CH, 2 * CH); }
    static constexpr uint32_t qkv_p(int n)  { return CV_P_END + n * A_P_BLOCK; }
    static constexpr uint32_t proj_p(int n) { return qkv_p(n) + HQKV; }
    static constexpr uint32_t ffn1_p(int n) { return proj_p(n) + CH; }
    static constexpr uint32_t ffn2_p(int n) { return ffn1_p(n) + 2 * CH; }
};
 
template<int H_, int W_, int C1_, int CH_, int C2_, int N_, int INNER_>
struct C3k2Layer {
    static constexpr int H = H_, W = W_, C1 = C1_, CH = CH_, C2 = C2_, N = N_, INNER = INNER_;
    static constexpr int HC = CH / 2, NPIX = H * W, CAT = (2 + N) * CH;
 
    static_assert(INNER >= 0 && INNER <= 2, "INNER: 0 = Bottleneck, 1 = C3k, 2 = Bottleneck + PSABlock attention");
    static_assert(C1 % BLK == 0 && C2 % BLK == 0 && CH % 16 == 0,
                  "C1 and C2 must be multiples of 16; CH a multiple of 16");
    static_assert(INNER == 0 || CH % 32 == 0,
                  "C3k branches are CH/2 wide and run in the 1x1 engine: CH must be a multiple of 32");
 
    using Lay   = C3k2Layout<H, W, C1, CH, C2, N, INNER>;
    using Tag   = std::integral_constant<int, INNER>;
    using IC0   = std::integral_constant<int, 0>;
    using IC1   = std::integral_constant<int, 1>;
    using IC2   = std::integral_constant<int, 2>;
 
    static constexpr int NH = Lay::NH, HD = Lay::HD, KD = Lay::KD, HQKV = Lay::HQKV;
    static_assert(INNER != 2 || (HQKV % 16 == 0 && HQKV <= GEMM_MAX_OC && 2 * CH <= GEMM_MAX_OC &&
                                 2 * CH <= GEMM_MAX_IC && HD % 2 == 0),
                  "attention block: qkv / ffn channel counts must fit the 1x1 engine");
    static_assert(INNER != 2 || (H * W <= ATTN_MAX_TOKENS && CH <= ATTN_MAX_C && HQKV <= ATTN_MAX_QKV),
                  "attention block: feature map or channel count exceeds the attention core's limits");
 
    // The variant that is not used is kept at one block so no array has size zero.
    static constexpr int NB0 = (INNER == 0 || INNER == 2) ? N : 1;   // Bottleneck (also first half of attn blocks)
    static constexpr int NB1 = (INNER == 1) ? N : 1;                  // C3k blocks
    static constexpr int NB2 = (INNER == 2) ? N : 1;                  // attention blocks
 
    // =================================================================================
    // Parameters
    // =================================================================================
    // int8 parameters (plain arrays only: Vitis rejects arrays of structs over 4096 bits).
    struct QWeights {
        word256_t eng_w[Lay::W_TOTAL];
        int32_t   eng_bias[Lay::P_TOTAL];
        uint16_t  eng_m[Lay::P_TOTAL];
        uint8_t   eng_shift[Lay::P_TOTAL];
        int8_t    cv1_lut[EPI_SILU_LUT_SIZE];
        int8_t    cv2_lut[EPI_SILU_LUT_SIZE];
 
        // INNER == 0: Bottleneck conv 1 (CH -> CH/2) and conv 2 (CH/2 -> CH), 3x3, software
        int8_t   bn_w1[NB0][HC][CH][3][3];
        int32_t  bn_b1[NB0][HC];
        uint16_t bn_m1[NB0][HC];
        uint8_t  bn_s1[NB0][HC];
        int8_t   bn_lut1[NB0][EPI_SILU_LUT_SIZE];
        int8_t   bn_w2[NB0][CH][HC][3][3];
        int32_t  bn_b2[NB0][CH];
        uint16_t bn_m2[NB0][CH];
        uint8_t  bn_s2[NB0][CH];
        int8_t   bn_lut2[NB0][EPI_SILU_LUT_SIZE];
 
        // INNER == 1: SiLU tables of k1, k2, k3 (their weights are in the engine arrays) and
        // the two Bottlenecks inside each C3k (index j), HC -> HC, 3x3, software
        int8_t   k_lut1[NB1][EPI_SILU_LUT_SIZE];
        int8_t   k_lut2[NB1][EPI_SILU_LUT_SIZE];
        int8_t   k_lut3[NB1][EPI_SILU_LUT_SIZE];
        int8_t   km_w1[NB1][2][HC][HC][3][3];
        int32_t  km_b1[NB1][2][HC];
        uint16_t km_m1[NB1][2][HC];
        uint8_t  km_s1[NB1][2][HC];
        int8_t   km_lut1[NB1][2][EPI_SILU_LUT_SIZE];
        int8_t   km_w2[NB1][2][HC][HC][3][3];
        int32_t  km_b2[NB1][2][HC];
        uint16_t km_m2[NB1][2][HC];
        uint8_t  km_s2[NB1][2][HC];
        int8_t   km_lut2[NB1][2][EPI_SILU_LUT_SIZE];
 
        // INNER == 2: qkv, proj, ffn1, ffn2 are engine arrays above (ffn1 needs a SiLU table);
        // the depthwise pe conv and the attention requant constants are here.
        int8_t   a_lut_ffn1[NB2][EPI_SILU_LUT_SIZE];
        int8_t   a_pe_w[NB2][CH][9];
        int32_t  a_pe_b[NB2][CH];
        uint16_t a_pe_m[NB2][CH];
        uint8_t  a_pe_s[NB2][CH];
        uint16_t a_m_idx[NB2];
        uint8_t  a_sh_idx[NB2];
        uint16_t a_m_av[NB2];
        uint8_t  a_sh_av[NB2];
        uint16_t a_exp[ATTN_EXP_ENTRIES];
    };
 
    // Float parameters (BN already folded), PyTorch layouts [out][in][ky][kx].
    struct FWeights {
        float cv1_w[2 * CH][C1];
        float cv1_b[2 * CH];
        float cv2_w[C2][CAT];
        float cv2_b[C2];
        // INNER == 0
        float bottleneck_cv1_w[NB0][HC][CH][3][3];
        float bottleneck_cv1_b[NB0][HC];
        float bottleneck_cv2_w[NB0][CH][HC][3][3];
        float bottleneck_cv2_b[NB0][CH];
        // INNER == 1:  cv3( cat( m(k_cv1(x)), k_cv2(x) ) ),  m = two Bottlenecks (index j)
        float k_cv1_w[NB1][HC][CH];
        float k_cv1_b[NB1][HC];
        float k_cv2_w[NB1][HC][CH];
        float k_cv2_b[NB1][HC];
        float km_c1_w[NB1][2][HC][HC][3][3];
        float km_c1_b[NB1][2][HC];
        float km_c2_w[NB1][2][HC][HC][3][3];
        float km_c2_b[NB1][2][HC];
        float k_cv3_w[NB1][CH][CH];
        float k_cv3_b[NB1][CH];
        // INNER == 2 (Bottleneck weights above, then PSABlock): qkv, depthwise pe, proj, ffn
        float at_qkv_w[NB2][HQKV][CH];
        float at_qkv_b[NB2][HQKV];
        float at_pe_w[NB2][CH][9];
        float at_pe_b[NB2][CH];
        float at_proj_w[NB2][CH][CH];
        float at_proj_b[NB2][CH];
        float at_ffn1_w[NB2][2 * CH][CH];
        float at_ffn1_b[NB2][2 * CH];
        float at_ffn2_w[NB2][CH][2 * CH];
        float at_ffn2_b[NB2][CH];
    };
 
    // Largest |value| seen at each point of the network while running calibration inputs.
    struct CalibStats {
        float x_max, cv1_pre, cv1_out, cv2_pre, cv2_out;
        float bn_c1_pre[NB0], bn_c1_out[NB0], bn_c2_pre[NB0], bn_c2_out[NB0], bn_out[NB0];
        float k1_pre[NB1], k1_out[NB1], k2_pre[NB1], k2_out[NB1], k3_pre[NB1], k3_out[NB1];
        float km_c1_pre[NB1][2], km_c1_out[NB1][2], km_c2_pre[NB1][2], km_c2_out[NB1][2], km_out[NB1][2];
        // INNER == 2
        float q_max[NB2], k_max[NB2], v_max[NB2];       // qkv output ranges per part
        float o_max[NB2], pe_max[NB2], xa_max[NB2];     // attention output, pe(v), their sum
        float proj_out[NB2], x2_max[NB2];
        float f1_pre[NB2], f1_out[NB2], f2_out[NB2], x3_max[NB2];
    };
 
    struct Scales {
        float x;  // input scale:  int8 = round(float / x)
        float c;  // scale shared by cv1 output, every block output and the concat
        float o;  // output scale: float = int8 * o
    };
 
    // =================================================================================
    // Hardware model (int8)
    // =================================================================================
    static void cv1_engine(const act_t in[H][W][C1], act_t out[H][W][2 * CH], const QWeights &q) {
        conv1x1_engine<H, W, C1, 2 * CH>(in, out, q.eng_w, q.eng_bias, q.eng_m, q.eng_shift,
                                         Lay::CV1_W_OFF, Lay::CV1_P_OFF, q.cv1_lut);
    }
    static void cv2_engine(const act_t in[H][W][CAT], act_t out[H][W][C2], const QWeights &q) {
        conv1x1_engine<H, W, CAT, C2>(in, out, q.eng_w, q.eng_bias, q.eng_m, q.eng_shift,
                                      Lay::CV2_W_OFF, Lay::CV2_P_OFF, q.cv2_lut);
    }
 
    // The three 1x1 convs of C3k block n (INNER == 1 only), exposed for the testbench.
    static void k1_engine(const act_t in[H][W][CH], act_t out[H][W][HC], const QWeights &q, int n) {
        conv1x1_engine<H, W, CH, HC>(in, out, q.eng_w, q.eng_bias, q.eng_m, q.eng_shift,
                                     Lay::k1_w(n), Lay::k1_p(n), q.k_lut1[n]);
    }
    static void k2_engine(const act_t in[H][W][CH], act_t out[H][W][HC], const QWeights &q, int n) {
        conv1x1_engine<H, W, CH, HC>(in, out, q.eng_w, q.eng_bias, q.eng_m, q.eng_shift,
                                     Lay::k2_w(n), Lay::k2_p(n), q.k_lut2[n]);
    }
    static void k3_engine(const act_t in[H][W][CH], act_t out[H][W][CH], const QWeights &q, int n) {
        conv1x1_engine<H, W, CH, CH>(in, out, q.eng_w, q.eng_bias, q.eng_m, q.eng_shift,
                                     Lay::k3_w(n), Lay::k3_p(n), q.k_lut3[n]);
    }
 
    // One inner block: plain Bottleneck (INNER == 0).
    static void block(const act_t in[H][W][CH], act_t out[H][W][CH], const QWeights &q, int n,
                      IC0) {
        bottleneck<H, W, CH, HC>(in, out,
                                 q.bn_w1[n], q.bn_b1[n], q.bn_m1[n], q.bn_s1[n], q.bn_lut1[n],
                                 q.bn_w2[n], q.bn_b2[n], q.bn_m2[n], q.bn_s2[n], q.bn_lut2[n]);
    }
 
    // One inner block: C3k (INNER == 1).   cv3( cat( m(cv1(x)), cv2(x) ) ), no outer residual.
    static void block(const act_t in[H][W][CH], act_t out[H][W][CH], const QWeights &q, int n,
                      IC1) {
        act_t a[H][W][HC];
        act_t b[H][W][HC];
        act_t skip[H][W][HC];
        act_t cat3[H][W][CH];
 
        k1_engine(in, a, q, n);
        k2_engine(in, skip, q, n);
 
        bottleneck<H, W, HC, HC>(a, b,
                                 q.km_w1[n][0], q.km_b1[n][0], q.km_m1[n][0], q.km_s1[n][0], q.km_lut1[n][0],
                                 q.km_w2[n][0], q.km_b2[n][0], q.km_m2[n][0], q.km_s2[n][0], q.km_lut2[n][0]);
        bottleneck<H, W, HC, HC>(b, a,
                                 q.km_w1[n][1], q.km_b1[n][1], q.km_m1[n][1], q.km_s1[n][1], q.km_lut1[n][1],
                                 q.km_w2[n][1], q.km_b2[n][1], q.km_m2[n][1], q.km_s2[n][1], q.km_lut2[n][1]);
 
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < HC; ++c) {
                    cat3[y][x][c]      = a[y][x][c];      // Bottleneck branch first
                    cat3[y][x][HC + c] = skip[y][x][c];   // then the cv2 branch
                }
 
        k3_engine(cat3, out, q, n);
    }
 
    // One inner block: Bottleneck + PSABlock (INNER == 2), Ultralytics:
    //   x1 = Bottleneck(x);   x2 = x1 + proj(o + pe(v));   x3 = x2 + ffn(x2)
    // Every residual tensor (x1, x2, x3 and the outputs added to them) shares the layer scale s.c, so
    // each add is a plain saturating int8 add. qkv, proj, ffn1, ffn2 run in the 1x1 engine.
    static void block(const act_t in[H][W][CH], act_t out[H][W][CH], const QWeights &q, int n, IC2) {
        act_t x1[H][W][CH], qkv[H][W][HQKV], o[H][W][CH], v[H][W][CH], pe[H][W][CH];
        act_t xa[H][W][CH], a[H][W][CH], x2[H][W][CH], f1[H][W][2 * CH], f2[H][W][CH];
 
        block(in, x1, q, n, IC0());                                     // Bottleneck + residual
 
        conv1x1_engine<H, W, CH, HQKV>(x1, qkv, q.eng_w, q.eng_bias, q.eng_m, q.eng_shift,
                                       Lay::qkv_w(n), Lay::qkv_p(n), q.cv1_lut, EPI_LINEAR_INT8);
        attention_core(&qkv[0][0][0], H * W, NH, KD, HD, q.a_m_idx[n], q.a_sh_idx[n],
                       q.a_m_av[n], q.a_sh_av[n], q.a_exp, &o[0][0][0], &v[0][0][0]);
        dwconv3x3_lin(&v[0][0][0], H, W, CH, &q.a_pe_w[n][0][0], q.a_pe_b[n], q.a_pe_m[n],
                      q.a_pe_s[n], &pe[0][0][0]);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < CH; ++c) xa[y][x][c] = attn_sat_add(o[y][x][c], pe[y][x][c]);
 
        conv1x1_engine<H, W, CH, CH>(xa, a, q.eng_w, q.eng_bias, q.eng_m, q.eng_shift,
                                     Lay::proj_w(n), Lay::proj_p(n), q.cv1_lut, EPI_LINEAR_INT8);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < CH; ++c) x2[y][x][c] = attn_sat_add(x1[y][x][c], a[y][x][c]);
 
        conv1x1_engine<H, W, CH, 2 * CH>(x2, f1, q.eng_w, q.eng_bias, q.eng_m, q.eng_shift,
                                         Lay::ffn1_w(n), Lay::ffn1_p(n), q.a_lut_ffn1[n]);
        conv1x1_engine<H, W, 2 * CH, CH>(f1, f2, q.eng_w, q.eng_bias, q.eng_m, q.eng_shift,
                                         Lay::ffn2_w(n), Lay::ffn2_p(n), q.cv1_lut, EPI_LINEAR_INT8);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < CH; ++c) out[y][x][c] = attn_sat_add(x2[y][x][c], f2[y][x][c]);
    }
 
    // The whole layer.
    static void run(const act_t input[H][W][C1], act_t output[H][W][C2], const QWeights &q) {
        // C2f structure: cv1 -> split -> chain of N inner blocks (every output kept) ->
        // concat (2+N)*CH channels -> cv2.
        act_t projected[H][W][2 * CH];
        act_t current[H][W][CH];
        act_t next[H][W][CH];
        act_t concatenated[H][W][CAT];
 
        // Pragma plan step 2: 16 banks along channels (one 128-bit word per cycle).
#pragma HLS ARRAY_PARTITION variable=projected    cyclic factor=16 dim=3
#pragma HLS ARRAY_PARTITION variable=current      cyclic factor=16 dim=3
#pragma HLS ARRAY_PARTITION variable=next         cyclic factor=16 dim=3
#pragma HLS ARRAY_PARTITION variable=concatenated cyclic factor=16 dim=3
 
        cv1_engine(input, projected, q);
 
        // Split [a | b] = projected. Pragma plan step 1: 16 channels per pipelined iteration.
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int blk = 0; blk < CH / BLK; ++blk) {
#pragma HLS PIPELINE II=1
                    for (int l = 0; l < BLK; ++l) {
                        const int c = blk * BLK + l;
                        current[y][x][c] = projected[y][x][CH + c];
                        concatenated[y][x][c] = projected[y][x][c];
                        concatenated[y][x][CH + c] = projected[y][x][CH + c];
                    }
                }
 
        for (int n = 0; n < N; ++n) {
            block(current, next, q, n, Tag());
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x)
                    for (int c = 0; c < CH; ++c) {
                        current[y][x][c] = next[y][x][c];
                        concatenated[y][x][(2 + n) * CH + c] = next[y][x][c];
                    }
        }
 
        cv2_engine(concatenated, output, q);
    }
 
    // =================================================================================
    // HOST ONLY: float reference + calibration statistics
    // =================================================================================
    static void float_block(const float cur[H][W][CH], float nxt[H][W][CH], const FWeights &w,
                            CalibStats &s, int n, IC0) {
        static float hidden[H][W][HC];
        static float transformed[H][W][CH];
        f_conv3x3<H, W, CH, HC>(cur, hidden, w.bottleneck_cv1_w[n], w.bottleneck_cv1_b[n],
                                s.bn_c1_pre[n], s.bn_c1_out[n]);
        f_conv3x3<H, W, HC, CH>(hidden, transformed, w.bottleneck_cv2_w[n], w.bottleneck_cv2_b[n],
                                s.bn_c2_pre[n], s.bn_c2_out[n]);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < CH; ++c) {
                    nxt[y][x][c] = cur[y][x][c] + transformed[y][x][c];
                    upd(s.bn_out[n], nxt[y][x][c]);
                }
    }
 
    static void float_block(const float cur[H][W][CH], float nxt[H][W][CH], const FWeights &w,
                            CalibStats &s, int n, IC1) {
        static float ka[H][W][HC], kskip[H][W][HC], khid[H][W][HC], ktr[H][W][HC], kcat[H][W][CH];
        f_conv1x1<H, W, CH, HC>(cur, ka,    w.k_cv1_w[n], w.k_cv1_b[n], s.k1_pre[n], s.k1_out[n]);
        f_conv1x1<H, W, CH, HC>(cur, kskip, w.k_cv2_w[n], w.k_cv2_b[n], s.k2_pre[n], s.k2_out[n]);
        for (int j = 0; j < 2; ++j) {   // two Bottlenecks, residual add each
            f_conv3x3<H, W, HC, HC>(ka, khid, w.km_c1_w[n][j], w.km_c1_b[n][j],
                                    s.km_c1_pre[n][j], s.km_c1_out[n][j]);
            f_conv3x3<H, W, HC, HC>(khid, ktr, w.km_c2_w[n][j], w.km_c2_b[n][j],
                                    s.km_c2_pre[n][j], s.km_c2_out[n][j]);
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x)
                    for (int c = 0; c < HC; ++c) {
                        ka[y][x][c] += ktr[y][x][c];
                        upd(s.km_out[n][j], ka[y][x][c]);
                    }
        }
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < HC; ++c) {
                    kcat[y][x][c]      = ka[y][x][c];
                    kcat[y][x][HC + c] = kskip[y][x][c];
                }
        f_conv1x1<H, W, CH, CH>(kcat, nxt, w.k_cv3_w[n], w.k_cv3_b[n], s.k3_pre[n], s.k3_out[n]);
    }
 
    static void float_block(const float cur[H][W][CH], float nxt[H][W][CH], const FWeights &w,
                            CalibStats &s, int n, IC2) {
        constexpr int NP = H * W, STRIDE = 2 * KD + HD;
        static float x1[H][W][CH], qkv[NP][HQKV], o[NP][CH], v[NP][CH], pe[NP][CH];
        static float xa[NP][CH], pr[NP][CH], x2[NP][CH], f1[NP][2 * CH], f2[NP][CH];
        float *X1 = &x1[0][0][0];
        float_block(cur, x1, w, s, n, IC0());                           // Bottleneck + residual
 
        for (int p = 0; p < NP; ++p)                                    // qkv (linear)
            for (int oc = 0; oc < HQKV; ++oc) {
                float acc = w.at_qkv_b[n][oc];
                for (int ic = 0; ic < CH; ++ic) acc += X1[p * CH + ic] * w.at_qkv_w[n][oc][ic];
                qkv[p][oc] = acc;
                const int part = oc % STRIDE;
                upd(part < KD ? s.q_max[n] : (part < 2 * KD ? s.k_max[n] : s.v_max[n]), acc);
            }
 
        const float scale = 1.0f / std::sqrt(static_cast<float>(KD));
        for (int p = 0; p < NP; ++p)
            for (int i = 0; i < NH; ++i)
                for (int d = 0; d < HD; ++d) v[p][i * HD + d] = qkv[p][i * STRIDE + 2 * KD + d];
        for (int i = 0; i < NH; ++i)
            for (int a = 0; a < NP; ++a) {
                float sc[NP], mx = -1e30f, sum = 0.0f;
                for (int b = 0; b < NP; ++b) {
                    float t = 0.0f;
                    for (int d = 0; d < KD; ++d) t += qkv[a][i * STRIDE + d] * qkv[b][i * STRIDE + KD + d];
                    sc[b] = t * scale;
                    mx = std::max(mx, sc[b]);
                }
                for (int b = 0; b < NP; ++b) { sc[b] = std::exp(sc[b] - mx); sum += sc[b]; }
                for (int d = 0; d < HD; ++d) {
                    float t = 0.0f;
                    for (int b = 0; b < NP; ++b) t += v[b][i * HD + d] * (sc[b] / sum);
                    o[a][i * HD + d] = t;
                }
            }
 
        for (int y = 0; y < H; ++y)                                     // pe: depthwise 3x3 on v
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < CH; ++c) {
                    float acc = w.at_pe_b[n][c];
                    for (int ky = 0; ky < 3; ++ky)
                        for (int kx = 0; kx < 3; ++kx) {
                            const int iy = y + ky - 1, ix = x + kx - 1;
                            if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                                acc += v[iy * W + ix][c] * w.at_pe_w[n][c][ky * 3 + kx];
                        }
                    pe[y * W + x][c] = acc;
                }
        for (int p = 0; p < NP; ++p)
            for (int c = 0; c < CH; ++c) {
                xa[p][c] = o[p][c] + pe[p][c];
                upd(s.o_max[n], o[p][c]); upd(s.pe_max[n], pe[p][c]); upd(s.xa_max[n], xa[p][c]);
            }
 
        for (int p = 0; p < NP; ++p)                                    // proj (linear), residual
            for (int oc = 0; oc < CH; ++oc) {
                float acc = w.at_proj_b[n][oc];
                for (int ic = 0; ic < CH; ++ic) acc += xa[p][ic] * w.at_proj_w[n][oc][ic];
                pr[p][oc] = acc;
                upd(s.proj_out[n], acc);
                x2[p][oc] = X1[p * CH + oc] + acc;
                upd(s.x2_max[n], x2[p][oc]);
            }
 
        for (int p = 0; p < NP; ++p)                                    // ffn: SiLU conv, linear conv
            for (int oc = 0; oc < 2 * CH; ++oc) {
                float acc = w.at_ffn1_b[n][oc];
                for (int ic = 0; ic < CH; ++ic) acc += x2[p][ic] * w.at_ffn1_w[n][oc][ic];
                upd(s.f1_pre[n], acc);
                f1[p][oc] = f_silu(acc);
                upd(s.f1_out[n], f1[p][oc]);
            }
        float *NX = &nxt[0][0][0];
        for (int p = 0; p < NP; ++p)
            for (int oc = 0; oc < CH; ++oc) {
                float acc = w.at_ffn2_b[n][oc];
                for (int ic = 0; ic < 2 * CH; ++ic) acc += f1[p][ic] * w.at_ffn2_w[n][oc][ic];
                f2[p][oc] = acc;
                upd(s.f2_out[n], acc);
                NX[p * CH + oc] = x2[p][oc] + acc;
                upd(s.x3_max[n], NX[p * CH + oc]);
            }
    }
 
    // If st is given, records ranges into it.
    static void float_run(const float input[H][W][C1], float output[H][W][C2], const FWeights &w,
                          CalibStats *st) {
        static CalibStats dummy;
        CalibStats &s = st ? *st : dummy;
 
        static float projected[H][W][2 * CH];
        static float current[H][W][CH];
        static float next[H][W][CH];
        static float concatenated[H][W][CAT];
 
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < C1; ++c) upd(s.x_max, input[y][x][c]);
 
        f_conv1x1<H, W, C1, 2 * CH>(input, projected, w.cv1_w, w.cv1_b, s.cv1_pre, s.cv1_out);
 
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < CH; ++c) {
                    current[y][x][c] = projected[y][x][CH + c];
                    concatenated[y][x][c] = projected[y][x][c];
                    concatenated[y][x][CH + c] = projected[y][x][CH + c];
                }
 
        for (int n = 0; n < N; ++n) {
            float_block(current, next, w, s, n, Tag());
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x)
                    for (int c = 0; c < CH; ++c) {
                        current[y][x][c] = next[y][x][c];
                        concatenated[y][x][(2 + n) * CH + c] = next[y][x][c];
                    }
        }
 
        f_conv1x1<H, W, CAT, C2>(concatenated, output, w.cv2_w, w.cv2_b, s.cv2_pre, s.cv2_out);
    }
 
    // =================================================================================
    // HOST ONLY: quantizer
    // Scales: cv1 output, every inner block's output and the concat share s.c.
    //   Bottleneck: output scale == input scale (plain int8 add for the residual).
    //   C3k:        k1, k2 and both Bottlenecks' outputs share s_k; k3 writes back to s.c.
    // =================================================================================
    static float block_out_max(const CalibStats &st, int n, IC0) {
        return std::max(st.bn_out[n], st.bn_c2_out[n]);
    }
    static float block_out_max(const CalibStats &st, int n, IC1) { return st.k3_out[n]; }
 
    static void quantize_block(const FWeights &w, const CalibStats &st, QWeights &q, const Scales &s,
                               int n, IC0) {
        const float eps = 1e-6f;
        std::vector<float> sw;
        const float s_mid = std::max(st.bn_c1_out[n], eps) / 127.0f;
 
        sw.assign(HC, 0.0f);
        quant_weights(&w.bottleneck_cv1_w[n][0][0][0][0], HC, CH * 9, &q.bn_w1[n][0][0][0][0], sw.data());
        fill_epi(w.bottleneck_cv1_b[n], sw.data(), HC, s.c, pre_scale(st.bn_c1_pre[n]), s_mid,
                 q.bn_b1[n], q.bn_m1[n], q.bn_s1[n], q.bn_lut1[n]);
 
        sw.assign(CH, 0.0f);
        quant_weights(&w.bottleneck_cv2_w[n][0][0][0][0], CH, HC * 9, &q.bn_w2[n][0][0][0][0], sw.data());
        fill_epi(w.bottleneck_cv2_b[n], sw.data(), CH, s_mid, pre_scale(st.bn_c2_pre[n]), s.c,
                 q.bn_b2[n], q.bn_m2[n], q.bn_s2[n], q.bn_lut2[n]);
    }
 
    static void quantize_block(const FWeights &w, const CalibStats &st, QWeights &q, const Scales &s,
                               int n, IC1) {
        const float eps = 1e-6f;
        std::vector<float> sw;
        std::vector<int8_t> wq;
 
        float kmax = std::max(st.k1_out[n], st.k2_out[n]);
        for (int j = 0; j < 2; ++j)
            kmax = std::max(kmax, std::max(st.km_out[n][j], st.km_c2_out[n][j]));
        const float s_k = std::max(kmax, eps) / 127.0f;
 
        for (int which = 0; which < 2; ++which) {   // k1, k2: CH -> HC, s.c -> s_k
            const float *wf = which == 0 ? &w.k_cv1_w[n][0][0] : &w.k_cv2_w[n][0][0];
            const float *bf = which == 0 ? w.k_cv1_b[n] : w.k_cv2_b[n];
            const float pre = which == 0 ? st.k1_pre[n] : st.k2_pre[n];
            const uint32_t woff = which == 0 ? Lay::k1_w(n) : Lay::k2_w(n);
            const uint32_t poff = which == 0 ? Lay::k1_p(n) : Lay::k2_p(n);
            int8_t *lut = which == 0 ? q.k_lut1[n] : q.k_lut2[n];
            sw.assign(HC, 0.0f);
            wq.assign(static_cast<size_t>(HC) * CH, 0);
            quant_weights(wf, HC, CH, wq.data(), sw.data());
            pack_ddr_weights(wq.data(), CH, HC, q.eng_w + woff);
            fill_epi(bf, sw.data(), HC, s.c, pre_scale(pre), s_k,
                     q.eng_bias + poff, q.eng_m + poff, q.eng_shift + poff, lut);
        }
 
        for (int j = 0; j < 2; ++j) {               // two Bottlenecks: s_k -> mid -> s_k
            const float s_mid = std::max(st.km_c1_out[n][j], eps) / 127.0f;
            sw.assign(HC, 0.0f);
            quant_weights(&w.km_c1_w[n][j][0][0][0][0], HC, HC * 9, &q.km_w1[n][j][0][0][0][0], sw.data());
            fill_epi(w.km_c1_b[n][j], sw.data(), HC, s_k, pre_scale(st.km_c1_pre[n][j]), s_mid,
                     q.km_b1[n][j], q.km_m1[n][j], q.km_s1[n][j], q.km_lut1[n][j]);
            sw.assign(HC, 0.0f);
            quant_weights(&w.km_c2_w[n][j][0][0][0][0], HC, HC * 9, &q.km_w2[n][j][0][0][0][0], sw.data());
            fill_epi(w.km_c2_b[n][j], sw.data(), HC, s_mid, pre_scale(st.km_c2_pre[n][j]), s_k,
                     q.km_b2[n][j], q.km_m2[n][j], q.km_s2[n][j], q.km_lut2[n][j]);
        }
 
        sw.assign(CH, 0.0f);                        // k3: CH -> CH, s_k -> s.c
        wq.assign(static_cast<size_t>(CH) * CH, 0);
        quant_weights(&w.k_cv3_w[n][0][0], CH, CH, wq.data(), sw.data());
        pack_ddr_weights(wq.data(), CH, CH, q.eng_w + Lay::k3_w(n));
        fill_epi(w.k_cv3_b[n], sw.data(), CH, s_k, pre_scale(st.k3_pre[n]), s.c,
                 q.eng_bias + Lay::k3_p(n), q.eng_m + Lay::k3_p(n), q.eng_shift + Lay::k3_p(n),
                 q.k_lut3[n]);
    }
 
    static float block_out_max(const CalibStats &st, int n, IC2) {
        float m = std::max(st.bn_out[n], st.bn_c2_out[n]);
        m = std::max(m, std::max(st.proj_out[n], st.x2_max[n]));
        return std::max(m, std::max(st.f2_out[n], st.x3_max[n]));
    }
 
    static void quantize_block(const FWeights &w, const CalibStats &st, QWeights &q, const Scales &s,
                               int n, IC2) {
        quantize_block(w, st, q, s, n, IC0());          // the Bottleneck half
 
        const float eps = 1e-6f;
        const float s_q = std::max(st.q_max[n], eps) / 127.0f;
        const float s_k = std::max(st.k_max[n], eps) / 127.0f;
        const float s_v = std::max(st.v_max[n], eps) / 127.0f;
        const float s_x = std::max(std::max(st.o_max[n], st.pe_max[n]), std::max(st.xa_max[n], eps)) / 127.0f;
        const float s_f1 = std::max(st.f1_out[n], eps) / 127.0f;
        constexpr int STRIDE = 2 * KD + HD;
 
        std::vector<float> sw, sout;
        std::vector<int8_t> wq;
 
        // qkv: CH -> HQKV, linear, input s.c; q, k, v channels get their own output scales
        sw.assign(HQKV, 0.0f);
        wq.assign(static_cast<size_t>(HQKV) * CH, 0);
        quant_weights(&w.at_qkv_w[n][0][0], HQKV, CH, wq.data(), sw.data());
        pack_ddr_weights(wq.data(), CH, HQKV, q.eng_w + Lay::qkv_w(n));
        sout.assign(HQKV, 0.0f);
        for (int oc = 0; oc < HQKV; ++oc) {
            const int part = oc % STRIDE;
            sout[oc] = part < KD ? s_q : (part < 2 * KD ? s_k : s_v);
        }
        fill_lin(w.at_qkv_b[n], sw.data(), HQKV, s.c, sout.data(), q.eng_bias + Lay::qkv_p(n),
                 q.eng_m + Lay::qkv_p(n), q.eng_shift + Lay::qkv_p(n));
 
        // pe: depthwise 3x3 on v (scale s_v), output at s_x
        sw.assign(CH, 0.0f);
        quant_weights(&w.at_pe_w[n][0][0], CH, 9, &q.a_pe_w[n][0][0], sw.data());
        sout.assign(CH, s_x);
        fill_lin(w.at_pe_b[n], sw.data(), CH, s_v, sout.data(), q.a_pe_b[n], q.a_pe_m[n], q.a_pe_s[n]);
 
        // attention constants: score difference -> exp table index, and o -> s_x
        make_mult(static_cast<double>(s_q) * s_k / std::sqrt(static_cast<double>(KD)) * ATTN_EXP_PER_UNIT,
                  q.a_m_idx[n], q.a_sh_idx[n]);
        make_mult(static_cast<double>(s_v) / (255.0 * s_x), q.a_m_av[n], q.a_sh_av[n]);
        for (int i = 0; i < ATTN_EXP_ENTRIES; ++i)
            q.a_exp[i] = static_cast<uint16_t>(std::lround(65535.0 * std::exp(-static_cast<double>(i) / ATTN_EXP_PER_UNIT)));
 
        // proj: CH -> CH linear, s_x -> s.c
        sw.assign(CH, 0.0f);
        wq.assign(static_cast<size_t>(CH) * CH, 0);
        quant_weights(&w.at_proj_w[n][0][0], CH, CH, wq.data(), sw.data());
        pack_ddr_weights(wq.data(), CH, CH, q.eng_w + Lay::proj_w(n));
        sout.assign(CH, s.c);
        fill_lin(w.at_proj_b[n], sw.data(), CH, s_x, sout.data(), q.eng_bias + Lay::proj_p(n),
                 q.eng_m + Lay::proj_p(n), q.eng_shift + Lay::proj_p(n));
 
        // ffn1: CH -> 2*CH with SiLU, s.c -> s_f1
        sw.assign(2 * CH, 0.0f);
        wq.assign(static_cast<size_t>(2 * CH) * CH, 0);
        quant_weights(&w.at_ffn1_w[n][0][0], 2 * CH, CH, wq.data(), sw.data());
        pack_ddr_weights(wq.data(), CH, 2 * CH, q.eng_w + Lay::ffn1_w(n));
        fill_epi(w.at_ffn1_b[n], sw.data(), 2 * CH, s.c, pre_scale(st.f1_pre[n]), s_f1,
                 q.eng_bias + Lay::ffn1_p(n), q.eng_m + Lay::ffn1_p(n), q.eng_shift + Lay::ffn1_p(n),
                 q.a_lut_ffn1[n]);
 
        // ffn2: 2*CH -> CH linear, s_f1 -> s.c
        sw.assign(CH, 0.0f);
        wq.assign(static_cast<size_t>(CH) * 2 * CH, 0);
        quant_weights(&w.at_ffn2_w[n][0][0], CH, 2 * CH, wq.data(), sw.data());
        pack_ddr_weights(wq.data(), 2 * CH, CH, q.eng_w + Lay::ffn2_w(n));
        sout.assign(CH, s.c);
        fill_lin(w.at_ffn2_b[n], sw.data(), CH, s_f1, sout.data(), q.eng_bias + Lay::ffn2_p(n),
                 q.eng_m + Lay::ffn2_p(n), q.eng_shift + Lay::ffn2_p(n));
    }
 
    static Scales quantize(const FWeights &w, const CalibStats &st, QWeights &q) {
        std::memset(static_cast<void *>(&q), 0, sizeof(q));
        const float eps = 1e-6f;
 
        Scales s;
        s.x = std::max(st.x_max, eps) / 127.0f;
        float cmax = st.cv1_out;
        for (int n = 0; n < N; ++n) cmax = std::max(cmax, block_out_max(st, n, Tag()));
        s.c = std::max(cmax, eps) / 127.0f;
        s.o = std::max(st.cv2_out, eps) / 127.0f;
 
        std::vector<float> sw;
        std::vector<int8_t> wq;
 
        sw.assign(2 * CH, 0.0f);                    // cv1: 1x1, C1 -> 2*CH, engine
        wq.assign(static_cast<size_t>(2 * CH) * C1, 0);
        quant_weights(&w.cv1_w[0][0], 2 * CH, C1, wq.data(), sw.data());
        pack_ddr_weights(wq.data(), C1, 2 * CH, q.eng_w + Lay::CV1_W_OFF);
        fill_epi(w.cv1_b, sw.data(), 2 * CH, s.x, pre_scale(st.cv1_pre), s.c,
                 q.eng_bias + Lay::CV1_P_OFF, q.eng_m + Lay::CV1_P_OFF,
                 q.eng_shift + Lay::CV1_P_OFF, q.cv1_lut);
 
        for (int n = 0; n < N; ++n) quantize_block(w, st, q, s, n, Tag());
 
        sw.assign(C2, 0.0f);                        // cv2: 1x1, (2+N)*CH -> C2, engine
        wq.assign(static_cast<size_t>(C2) * CAT, 0);
        quant_weights(&w.cv2_w[0][0], C2, CAT, wq.data(), sw.data());
        pack_ddr_weights(wq.data(), CAT, C2, q.eng_w + Lay::CV2_W_OFF);
        fill_epi(w.cv2_b, sw.data(), C2, s.c, pre_scale(st.cv2_pre), s.o,
                 q.eng_bias + Lay::CV2_P_OFF, q.eng_m + Lay::CV2_P_OFF,
                 q.eng_shift + Lay::CV2_P_OFF, q.cv2_lut);
        return s;
    }
};
 
#endif
 