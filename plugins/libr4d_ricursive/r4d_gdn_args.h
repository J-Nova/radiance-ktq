/* r4d_gdn_args.h -- argument helpers for dtype checks and raw launch status returns. */
#ifndef R4D_GDN_ARGS_H
#define R4D_GDN_ARGS_H

#include "r4d_args.h"

/* Check an operand's dtype (an absent optional operand passes). */
static inline int r4d_dt(const RadTensor* t, uint32_t want) {
    if (!t) return RAD_OK;
    return t->dtype == want ? RAD_OK : RAD_E_DTYPE;
}
#define R4D_DT(t, want) \
    do { const int _d = r4d_dt((t), (want)); if (_d != RAD_OK) return R4D_NO(_d); } while (0)

/* Map a raw launch return code (0 ok, <0 geometry error, >0 hipError_t) to a RAD status. */
static inline int r4d_raw_status(int rc, const char* file, int line) {
    if (rc == 0) return RAD_OK;
    return r4d_refused(rc < 0 ? RAD_E_SHAPE : RAD_E_DEVICE, file, line);
}
#define R4D_RAW(rc) r4d_raw_status((rc), __FILE__, __LINE__)

#endif  /* R4D_GDN_ARGS_H */
