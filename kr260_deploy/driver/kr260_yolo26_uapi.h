/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
#ifndef KR260_YOLO26_UAPI_H
#define KR260_YOLO26_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define KR260_MAX_OUTPUT_SLICES 16
#define KR260_MAX_DETS          300

/* Load model weights, LUTs, ops schedule, and allocate persistent arena once. */
struct kr260_yolo_load {
	__u64 ops_u32;
	__u64 weights_256;
	__u64 weights_dw;
	__u64 bias_folded;
	__u64 requant_m;
	__u64 requant_shift;
	__u64 silu_luts;
	__u64 res_luts;
	__u32 arena_bytes;
	__u32 ops_bytes;
	__u32 weights_256_bytes;
	__u32 weights_dw_bytes;
	__u32 bias_bytes;
	__u32 requant_m_bytes;
	__u32 requant_shift_bytes;
	__u32 silu_luts_bytes;
	__u32 res_luts_bytes;
	__u32 num_ops;
	__s32 result;
};

struct kr260_tensor_slice {
	__u32 arena_byte_off;
	__u32 num_bytes;
	__u64 user_ptr;
};

/* Copy input tensor into arena, run yolo26n_seg_top, copy requested output slices. */
struct kr260_yolo_infer {
	__u64 input_ptr;
	__u32 input_byte_off;
	__u32 input_bytes;
	__u32 num_outputs;
	__u32 hw_time_us;
	struct kr260_tensor_slice outputs[KR260_MAX_OUTPUT_SLICES];
	__s32 result;
};

/* Run Hanuman's norm_quant_stream_optimized on 320x320 packed BGR uint32 pixels. */
struct kr260_yolo_preproc {
	__u64 bgr_u32;		/* uint32_t[320*320] */
	__u64 out_r;		/* int8_t[320*320] */
	__u64 out_g;		/* int8_t[320*320] */
	__u64 out_b;		/* int8_t[320*320] */
	__u32 gain_q24;
	__s32 zero_point;
	__u32 hw_time_us;
	__s32 hw_status;
	__s32 result;
};

/* Run Hanuman's mask_proto_gemm + mask_upsample_bin_optimized. */
struct kr260_yolo_postproc {
	__u64 prototypes;	/* float[32*80*80] */
	__u64 coefficients;	/* float[count*32] */
	__u64 boxes;		/* float[count*4] */
	__u64 masks;		/* uint8_t[count*320*320] */
	__u32 count;
	__u32 hw_time_us;
	__s32 hw_status;
	__s32 result;
};

#define KR260_YOLO_LOAD_MODEL   _IOWR('Z', 0, struct kr260_yolo_load)
#define KR260_YOLO_RUN_INFER    _IOWR('Z', 1, struct kr260_yolo_infer)
#define KR260_YOLO_RUN_PREPROC  _IOWR('Z', 2, struct kr260_yolo_preproc)
#define KR260_YOLO_RUN_POSTPROC _IOWR('Z', 3, struct kr260_yolo_postproc)

#endif
