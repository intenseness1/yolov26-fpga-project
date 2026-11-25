/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note */
#ifndef KR260_POSTPROCESS_UAPI_H
#define KR260_POSTPROCESS_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

enum kr260_postprocess_stage {
	KR260_STAGE_REQUEST,
	KR260_STAGE_DMA,
	KR260_STAGE_GEMM,
	KR260_STAGE_UPSAMPLE,
	KR260_STAGE_COPY_OUT,
};

/* User virtual addresses. The driver owns and programs all DMA addresses. */
struct kr260_postprocess_run {
	__u64 prototypes;
	__u64 coefficients;
	__u64 boxes;
	__u64 masks;
	__u32 count;
	__s32 result;		/* 0 or negative Linux errno */
	__s32 stage;
	__s32 hw_status;	/* signed HLS ap_return, if available */
};

#define KR260_POSTPROCESS_RUN _IOWR('Y', 0, struct kr260_postprocess_run)

#endif
