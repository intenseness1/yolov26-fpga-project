#ifndef C3K2_IMAGE_H
#define C3K2_IMAGE_H
 
// HOST ONLY. Turns the quantizer's per-layer parameters (C3k2Layer<...>::QWeights) into the flat
// arrays that the runtime kernel c3k2() reads from DDR, plus the layer's descriptor.
// One C3k2Image holds the parameters of every layer of the model; each add_layer() call appends
// one layer and returns its descriptor with absolute offsets into the shared arrays.
#include <vector>
 
#include "c3k2_layer.h"   // from ../multi
#include "c3k2.h"
 
struct C3k2Image {
    std::vector<word256_t> w1;      // 1x1 weights, engine DDR order
    std::vector<int8_t>    w3;      // flat int8 [c][ky][kx]: attention pe depthwise conv only
    std::vector<word256_t> w3p;     // dense 3x3 weights packed for conv3x3_silu_s1 (word256 units)
    std::vector<int32_t>   bias;
    std::vector<uint16_t>  req_m;
    std::vector<uint8_t>   req_shift;
    std::vector<int8_t>    luts;    // 1024 entries per SiLU table
    std::vector<ConvRec>   recs;    // per-block conv records, all layers
};
 
inline uint32_t add_lut(C3k2Image &im, const int8_t *lut) {
    const uint32_t off = static_cast<uint32_t>(im.luts.size());
    im.luts.insert(im.luts.end(), lut, lut + EPI_SILU_LUT_SIZE);
    return off;
}
inline uint32_t add_params(C3k2Image &im, const int32_t *b, const uint16_t *m, const uint8_t *s, int n) {
    const uint32_t off = static_cast<uint32_t>(im.bias.size());
    im.bias.insert(im.bias.end(), b, b + n);
    im.req_m.insert(im.req_m.end(), m, m + n);
    im.req_shift.insert(im.req_shift.end(), s, s + n);
    return off;
}
inline uint32_t add_w3(C3k2Image &im, const int8_t *w, size_t count) {
    const uint32_t off = static_cast<uint32_t>(im.w3.size());
    im.w3.insert(im.w3.end(), w, w + count);
    return off;
}
 
// Packs dense 3x3 weights w[oc][ic][ky][kx] into the 3x3 block's layout and returns the word256 offset:
//   [((oc_tile*9 + tap)*ic_blks + ic_blk)*8 + pair],  lo128 = oc lane 2*pair, hi128 = oc lane 2*pair+1,
//   lane l of a word = input channel ic_blk*16 + l;  tap = ky*3 + kx; lanes beyond oc / ic are zero.
inline uint32_t add_w3p(C3k2Image &im, const int8_t *w, int oc, int ic) {
    const uint32_t off = static_cast<uint32_t>(im.w3p.size());
    const int ic_blks = (ic + 15) / 16, oc_tiles = (oc + 15) / 16;
    im.w3p.resize(off + size_t(oc_tiles) * 9 * ic_blks * GEMM_BEATS_PER_BLK);
    auto word = [&](int o, int tap, int blk) {
        word128_t wd = make_zero_word128();
        if (o < oc)
            for (int l = 0; l < 16 && blk * 16 + l < ic; ++l)
                set_lane_i8(wd, l, w[((size_t(o) * ic + blk * 16 + l) * 3 + tap / 3) * 3 + tap % 3]);
        return wd;
    };
    for (int t = 0; t < oc_tiles; ++t)
        for (int tap = 0; tap < 9; ++tap)
            for (int b = 0; b < ic_blks; ++b)
                for (int pair = 0; pair < GEMM_BEATS_PER_BLK; ++pair)
                    im.w3p[off + ((size_t(t) * 9 + tap) * ic_blks + b) * GEMM_BEATS_PER_BLK + pair] =
                        make_word256(word(t * 16 + 2 * pair, tap, b), word(t * 16 + 2 * pair + 1, tap, b));
    return off;
}
 
// Activation words needed in DDR for one layer (input + output + concat + C3k scratch).
template<class L>
constexpr uint32_t act_words() {
    return L::NPIX * (L::C1 / 16 + L::C2 / 16 + L::CAT / 16 + L::CH / 16);
}
 
// Appends one layer; `act_cursor` is the next free word in the activation pool.
template<class L>
C3k2Desc add_layer(C3k2Image &im, const typename L::QWeights &q, uint32_t &act_cursor) {
    using Lay = typename L::Lay;
    constexpr int CH = L::CH, HC = L::HC;
 
    C3k2Desc d;
    std::memset(&d, 0, sizeof(d));
    d.h = L::H; d.w = L::W; d.c1 = L::C1; d.ch = CH; d.c2 = L::C2; d.n = L::N; d.inner = L::INNER;
    d.in_off   = act_cursor; act_cursor += L::NPIX * (L::C1 / 16);
    d.out_off  = act_cursor; act_cursor += L::NPIX * (L::C2 / 16);
    d.cat_off  = act_cursor; act_cursor += L::NPIX * (L::CAT / 16);
    d.cat3_off = act_cursor; act_cursor += L::NPIX * (CH / 16);
 
    // engine arrays are copied whole; every 1x1 conv's offset inside them is relative to here
    const uint32_t w1_base = static_cast<uint32_t>(im.w1.size());
    im.w1.insert(im.w1.end(), q.eng_w, q.eng_w + Lay::W_TOTAL);
    const uint32_t p_base = add_params(im, q.eng_bias, q.eng_m, q.eng_shift, Lay::P_TOTAL);
 
    d.cv1 = {w1_base + Lay::CV1_W_OFF, p_base + Lay::CV1_P_OFF, add_lut(im, q.cv1_lut)};
    d.cv2 = {w1_base + Lay::CV2_W_OFF, p_base + Lay::CV2_P_OFF, add_lut(im, q.cv2_lut)};
 
    d.rec_base = static_cast<uint32_t>(im.recs.size());
    for (int n = 0; n < L::N; ++n) {
        if (L::INNER == 0 || L::INNER == 2) {
            im.recs.push_back({add_w3p(im, &q.bn_w1[n][0][0][0][0], HC, CH),
                               add_params(im, q.bn_b1[n], q.bn_m1[n], q.bn_s1[n], HC),
                               add_lut(im, q.bn_lut1[n])});
            im.recs.push_back({add_w3p(im, &q.bn_w2[n][0][0][0][0], CH, HC),
                               add_params(im, q.bn_b2[n], q.bn_m2[n], q.bn_s2[n], CH),
                               add_lut(im, q.bn_lut2[n])});
            if (L::INNER == 2) {
                // qkv, proj, ffn2 are linear (no table: lut_off 0 is never read); ffn1 has a SiLU table
                im.recs.push_back({w1_base + Lay::qkv_w(n),  p_base + Lay::qkv_p(n),  0});
                im.recs.push_back({w1_base + Lay::proj_w(n), p_base + Lay::proj_p(n), 0});
                im.recs.push_back({w1_base + Lay::ffn1_w(n), p_base + Lay::ffn1_p(n), add_lut(im, q.a_lut_ffn1[n])});
                im.recs.push_back({w1_base + Lay::ffn2_w(n), p_base + Lay::ffn2_p(n), 0});
                ConvRec pe;
                pe.w_off   = add_w3(im, &q.a_pe_w[n][0][0], size_t(CH) * 9);
                pe.p_off   = add_params(im, q.a_pe_b[n], q.a_pe_m[n], q.a_pe_s[n], CH);
                {   // per-channel parameters for the engine's AV step: hd copies of (0, m_av, sh_av)
                    std::vector<int32_t>  zbv(Lay::HD, 0);
                    std::vector<uint16_t> mv(Lay::HD, q.a_m_av[n]);
                    std::vector<uint8_t>  sv(Lay::HD, q.a_sh_av[n]);
                    pe.lut_off = add_params(im, zbv.data(), mv.data(), sv.data(), Lay::HD);
                }
                const int32_t  zb[2]  = {0, 0};
                const uint16_t cm[2]  = {q.a_m_idx[n], q.a_m_av[n]};
                const uint8_t  cs[2]  = {q.a_sh_idx[n], q.a_sh_av[n]};
                pe.aux0 = add_params(im, zb, cm, cs, 2);
                std::vector<int32_t> zb512(ATTN_EXP_ENTRIES, 0);
                std::vector<uint8_t> zs512(ATTN_EXP_ENTRIES, 0);
                pe.aux1 = add_params(im, zb512.data(), q.a_exp, zs512.data(), ATTN_EXP_ENTRIES);
                im.recs.push_back(pe);
            }
        } else {
            im.recs.push_back({w1_base + Lay::k1_w(n), p_base + Lay::k1_p(n), add_lut(im, q.k_lut1[n])});
            im.recs.push_back({w1_base + Lay::k2_w(n), p_base + Lay::k2_p(n), add_lut(im, q.k_lut2[n])});
            im.recs.push_back({w1_base + Lay::k3_w(n), p_base + Lay::k3_p(n), add_lut(im, q.k_lut3[n])});
            for (int j = 0; j < 2; ++j) {
                im.recs.push_back({add_w3p(im, &q.km_w1[n][j][0][0][0][0], HC, HC),
                                   add_params(im, q.km_b1[n][j], q.km_m1[n][j], q.km_s1[n][j], HC),
                                   add_lut(im, q.km_lut1[n][j])});
                im.recs.push_back({add_w3p(im, &q.km_w2[n][j][0][0][0][0], HC, HC),
                                   add_params(im, q.km_b2[n][j], q.km_m2[n][j], q.km_s2[n][j], HC),
                                   add_lut(im, q.km_lut2[n][j])});
            }
        }
    }
    return d;
}
 
#endif
 