// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance libr4d/r4d_ds41_elem.hip and libgeneric/gen_router.hip (v2.10.1), modified for KTQ.
/* r4d_ds41_router.hip -- chained single-workgroup `router_scored_topk_scatter` for DeepSeek-V4.1
 * (M <= 64, n_expert <= 512, top_k <= 32, M * top_k <= 1024). Fuses sqrtsoftplus / sigmoid /
 * softmax correction-bias top-k selection, stable counting sort into sorted_tok / expert_offset /
 * expert_count, optional ungated shared gate 1.0 fill, and optional inverse map in ONE chained
 * launch. Uses stock's exact float-float + double-fallback exp/log1p so bits match libref. */

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "r4d_args.h"
#include "../../common/r4d_chain.h"
#include "r4d_common.h"
#include "r4d_ds41_dev.h"
#include "r4d_emit.h"
#include "r4d_plugin.h"

namespace {

enum { kRsSigmoid = 0, kRsSqrtSoftplus = 1, kRsSoftmax = 2 };
constexpr uint32_t kRsWave         = 32;
constexpr uint32_t kRsMaxExpert    = 512;
constexpr uint32_t kRsMaxProtect   = 8;
constexpr uint32_t kRsScatterSmall = 1024;

struct RsProtect {
    uint32_t n;
    uint16_t e[kRsMaxProtect];
};

__device__ __forceinline__ int32_t rs_sort_place_lds(int32_t e, uint32_t n_local,
                                                     uint32_t pn, const uint16_t* pe) {
    if (pn == 0u) return e;
    int32_t below = 0;
#pragma unroll 1
    for (uint32_t j = 0; j < pn; ++j) {
        const int32_t pj = (int32_t)pe[j];
        if (pj == e) return (int32_t)(n_local - pn + j);
        below += pj < e;
    }
    return e - below;
}

int rs_protect_of(const RadArgs* a, long long n_local, RsProtect* p) {
    *p = RsProtect{};
    const char* s = r4d_gets(a, "protect");
    if (!s) return RAD_OK;
    long long prev = -1;
    while (*s) {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v <= prev || v >= n_local || p->n >= kRsMaxProtect)
            return R4D_NO(RAD_E_SHAPE);
        p->e[p->n++] = (uint16_t)v;
        prev = v;
        s = end;
        if (*s == ',') ++s;
        else if (*s) return R4D_NO(RAD_E_SHAPE);
    }
    return RAD_OK;
}

__device__ __constant__ uint32_t kRsExpHi[64] = {
    0x3f800000u, 0x3f8164d2u, 0x3f82cd87u, 0x3f843a29u, 0x3f85aac3u, 0x3f871f62u, 0x3f88980fu, 0x3f8a14d5u,
    0x3f8b95c2u, 0x3f8d1adfu, 0x3f8ea43au, 0x3f9031dcu, 0x3f91c3d3u, 0x3f935a2bu, 0x3f94f4f0u, 0x3f96942du,
    0x3f9837f0u, 0x3f99e046u, 0x3f9b8d3au, 0x3f9d3edau, 0x3f9ef532u, 0x3fa0b051u, 0x3fa27043u, 0x3fa43516u,
    0x3fa5fed7u, 0x3fa7cd94u, 0x3fa9a15bu, 0x3fab7a3au, 0x3fad583fu, 0x3faf3b79u, 0x3fb123f6u, 0x3fb311c4u,
    0x3fb504f3u, 0x3fb6fd92u, 0x3fb8fbafu, 0x3fbaff5bu, 0x3fbd08a4u, 0x3fbf179au, 0x3fc12c4du, 0x3fc346cdu,
    0x3fc5672au, 0x3fc78d75u, 0x3fc9b9beu, 0x3fcbec15u, 0x3fce248cu, 0x3fd06334u, 0x3fd2a81eu, 0x3fd4f35bu,
    0x3fd744fdu, 0x3fd99d16u, 0x3fdbfbb8u, 0x3fde60f5u, 0x3fe0ccdfu, 0x3fe33f89u, 0x3fe5b907u, 0x3fe8396au,
    0x3feac0c7u, 0x3fed4f30u, 0x3fefe4bau, 0x3ff28177u, 0x3ff5257du, 0x3ff7d0dfu, 0x3ffa83b3u, 0x3ffd3e0cu,
};
__device__ __constant__ uint32_t kRsExpLo[64] = {
    0x00000000u, 0xb1c43fd0u, 0xb34ea7a9u, 0xb2f14c87u, 0x334f9891u, 0xb352c2e6u, 0xb37eda4bu, 0x336a92deu,
    0xb260aba1u, 0x3336fcb7u, 0xb3697465u, 0x330628cdu, 0x33675624u, 0x32bc4f9cu, 0xb32e0212u, 0x32dc8061u,
    0x33231b71u, 0xb359be90u, 0xb30c5563u, 0xb331a601u, 0x33412342u, 0x31fb9715u, 0x30c3125au, 0xb323ec33u,
    0xb32c9d5eu, 0xb3162d36u, 0xb3162b08u, 0xb314ad82u, 0xb22deaf6u, 0xb3252debu, 0xb37c5aa8u, 0x32154889u,
    0x32cfe77au, 0xb266b974u, 0x330ec5f7u, 0xb31bd983u, 0xb3414fe8u, 0xb3130b1au, 0xb2d6663eu, 0xb2976da2u,
    0x320aa837u, 0xb2dd5119u, 0xb37323a2u, 0xb006c6c2u, 0x3228fc24u, 0xb2944353u, 0xb35c1daau, 0xb3286024u,
    0xb2d4a58au, 0xb2f61d41u, 0xb3504a1cu, 0xb37b43e3u, 0xb21eab59u, 0x33657d15u, 0xb2441be6u, 0x33207898u,
    0xb24116deu, 0x3276cca1u, 0xb348464au, 0x32f167ffu, 0x32292436u, 0x336615a2u, 0xb2923758u, 0x31cf486cu,
};
__device__ __constant__ uint32_t kRsLogR[256] = {
    0x3f800000u, 0x3f7f00ffu, 0x3f7e03f8u, 0x3f7d08e5u, 0x3f7c0fc1u, 0x3f7b1885u, 0x3f7a232du, 0x3f792fb2u,
    0x3f783e10u, 0x3f774e40u, 0x3f76603eu, 0x3f757404u, 0x3f74898du, 0x3f73a0d5u, 0x3f72b9d6u, 0x3f71d48cu,
    0x3f70f0f1u, 0x3f700f01u, 0x3f6f2eb7u, 0x3f6e500fu, 0x3f6d7304u, 0x3f6c9791u, 0x3f6bbdb3u, 0x3f6ae564u,
    0x3f6a0ea1u, 0x3f693965u, 0x3f6865acu, 0x3f679373u, 0x3f66c2b4u, 0x3f65f36du, 0x3f652598u, 0x3f645933u,
    0x3f638e39u, 0x3f62c4a7u, 0x3f61fc78u, 0x3f6135aau, 0x3f607038u, 0x3f5fac1fu, 0x3f5ee95cu, 0x3f5e27ebu,
    0x3f5d67c9u, 0x3f5ca8f1u, 0x3f5beb62u, 0x3f5b2f17u, 0x3f5a740eu, 0x3f59ba42u, 0x3f5901b2u, 0x3f584a5au,
    0x3f579436u, 0x3f56df44u, 0x3f562b81u, 0x3f5578e9u, 0x3f54c77bu, 0x3f541733u, 0x3f53680du, 0x3f52ba08u,
    0x3f520d21u, 0x3f516154u, 0x3f50b6a0u, 0x3f500d01u, 0x3f4f6475u, 0x3f4ebcf9u, 0x3f4e168au, 0x3f4d7127u,
    0x3f4ccccdu, 0x3f4c2978u, 0x3f4b8728u, 0x3f4ae5d8u, 0x3f4a4588u, 0x3f49a634u, 0x3f4907dau, 0x3f486a79u,
    0x3f47ce0cu, 0x3f473294u, 0x3f46980cu, 0x3f45fe74u, 0x3f4565c8u, 0x3f44ce08u, 0x3f443730u, 0x3f43a13eu,
    0x3f430c31u, 0x3f427806u, 0x3f41e4bcu, 0x3f415250u, 0x3f40c0c1u, 0x3f40300cu, 0x3f3fa030u, 0x3f3f112bu,
    0x3f3e82fau, 0x3f3df59du, 0x3f3d6910u, 0x3f3cdd53u, 0x3f3c5264u, 0x3f3bc841u, 0x3f3b3ee7u, 0x3f3ab656u,
    0x3f3a2e8cu, 0x3f39a786u, 0x3f392144u, 0x3f389bc3u, 0x3f381703u, 0x3f379301u, 0x3f370fbbu, 0x3f368d31u,
    0x3f360b61u, 0x3f358a48u, 0x3f3509e7u, 0x3f348a3au, 0x3f340b41u, 0x3f338cfau, 0x3f330f63u, 0x3f32927cu,
    0x3f321643u, 0x3f319ab6u, 0x3f311fd4u, 0x3f30a59bu, 0x3f302c0bu, 0x3f2fb322u, 0x3f2f3adeu, 0x3f2ec33eu,
    0x3f2e4c41u, 0x3f2dd5e6u, 0x3f2d602bu, 0x3f2ceb10u, 0x3f2c7692u, 0x3f2c02b0u, 0x3f2b8f6au, 0x3f2b1cbeu,
    0x3f2aaaabu, 0x3f2a392fu, 0x3f29c84au, 0x3f2957fbu, 0x3f28e83fu, 0x3f287917u, 0x3f280a81u, 0x3f279c7bu,
    0x3f272f05u, 0x3f26c21eu, 0x3f2655c4u, 0x3f25e9f7u, 0x3f257eb5u, 0x3f2513fdu, 0x3f24a9cfu, 0x3f244029u,
    0x3f23d70au, 0x3f236e72u, 0x3f23065eu, 0x3f229ecfu, 0x3f2237c3u, 0x3f21d13au, 0x3f216b31u, 0x3f2105a9u,
    0x3f20a0a1u, 0x3f203c17u, 0x3f1fd80au, 0x3f1f747au, 0x3f1f1166u, 0x3f1eaecdu, 0x3f1e4cadu, 0x3f1deb07u,
    0x3f1d89d9u, 0x3f1d2922u, 0x3f1cc8e1u, 0x3f1c6917u, 0x3f1c09c1u, 0x3f1baadfu, 0x3f1b4c70u, 0x3f1aee73u,
    0x3f1a90e8u, 0x3f1a33cdu, 0x3f19d723u, 0x3f197ae7u, 0x3f191f1au, 0x3f18c3bbu, 0x3f1868c8u, 0x3f180e41u,
    0x3f17b426u, 0x3f175a75u, 0x3f17012eu, 0x3f16a850u, 0x3f164fdau, 0x3f15f7ccu, 0x3f15a025u, 0x3f1548e5u,
    0x3f14f209u, 0x3f149b93u, 0x3f144581u, 0x3f13efd2u, 0x3f139a86u, 0x3f13459cu, 0x3f12f114u, 0x3f129cecu,
    0x3f124925u, 0x3f11f5bdu, 0x3f11a2b4u, 0x3f115009u, 0x3f10fdbcu, 0x3f10abccu, 0x3f105a38u, 0x3f100901u,
    0x3f0fb824u, 0x3f0f67a2u, 0x3f0f177au, 0x3f0ec7abu, 0x3f0e7835u, 0x3f0e2918u, 0x3f0dda52u, 0x3f0d8be3u,
    0x3f0d3dcbu, 0x3f0cf009u, 0x3f0ca29cu, 0x3f0c5584u, 0x3f0c08c1u, 0x3f0bbc51u, 0x3f0b7034u, 0x3f0b246bu,
    0x3f0ad8f3u, 0x3f0a8dcdu, 0x3f0a42f8u, 0x3f09f874u, 0x3f09ae41u, 0x3f09645cu, 0x3f091ac7u, 0x3f08d181u,
    0x3f088889u, 0x3f083fdeu, 0x3f07f781u, 0x3f07af70u, 0x3f0767abu, 0x3f072033u, 0x3f06d905u, 0x3f069223u,
    0x3f064b8au, 0x3f06053cu, 0x3f05bf37u, 0x3f05797cu, 0x3f053408u, 0x3f04eeddu, 0x3f04a9fau, 0x3f04655eu,
    0x3f042108u, 0x3f03dcf9u, 0x3f039930u, 0x3f0355adu, 0x3f03126fu, 0x3f02cf75u, 0x3f028cc0u, 0x3f024a4eu,
    0x3f020821u, 0x3f01c636u, 0x3f01848eu, 0x3f014328u, 0x3f010204u, 0x3f00c122u, 0x3f008081u, 0x3f004020u,
};
__device__ __constant__ uint32_t kRsLogHi[256] = {
    0x00000000u, 0x3b7f8056u, 0x3bff015bu, 0x3c3ee24fu, 0x3c7e0545u, 0x3c9e752fu, 0x3cbdc8d6u, 0x3cdcfe05u,
    0x3cfc14c8u, 0x3d0d86c8u, 0x3d1cf437u, 0x3d2c52dbu, 0x3d3ba2ceu, 0x3d4ae41bu, 0x3d5a16f0u, 0x3d693b59u,
    0x3d785185u, 0x3d83acc1u, 0x3d8b29b9u, 0x3d929fb1u, 0x3d9a0ebau, 0x3da176e7u, 0x3da8d837u, 0x3db032c5u,
    0x3db78694u, 0x3dbed3b5u, 0x3dc61a33u, 0x3dcd5a11u, 0x3dd4936cu, 0x3ddbc63fu, 0x3de2f2a6u, 0x3dea189du,
    0x3df1383au, 0x3df85182u, 0x3dff648au, 0x3e0338a8u, 0x3e06bbf4u, 0x3e0a3c2eu, 0x3e0db958u, 0x3e11337au,
    0x3e14aa96u, 0x3e181ebau, 0x3e1b8fe1u, 0x3e1efe16u, 0x3e22695au, 0x3e25d1b9u, 0x3e29372fu, 0x3e2c99c5u,
    0x3e2ff983u, 0x3e33566au, 0x3e36b07eu, 0x3e3a07cau, 0x3e3d5c48u, 0x3e40ae03u, 0x3e43fd04u, 0x3e474948u,
    0x3e4a92d4u, 0x3e4dd9b3u, 0x3e511de0u, 0x3e545f67u, 0x3e579e49u, 0x3e5ada8cu, 0x3e5e1436u, 0x3e614b44u,
    0x3e647fbdu, 0x3e67b1adu, 0x3e6ae10au, 0x3e6e0de7u, 0x3e71383bu, 0x3e746013u, 0x3e778570u, 0x3e7aa850u,
    0x3e7dc8c6u, 0x3e807362u, 0x3e82012eu, 0x3e838dc3u, 0x3e851928u, 0x3e86a35au, 0x3e882c5fu, 0x3e89b438u,
    0x3e8b3ae5u, 0x3e8cc06au, 0x3e8e44c6u, 0x3e8fc7fdu, 0x3e914a0fu, 0x3e92cb01u, 0x3e944ad0u, 0x3e95c981u,
    0x3e974716u, 0x3e98c38du, 0x3e9a3eeeu, 0x3e9bb934u, 0x3e9d3263u, 0x3e9eaa7cu, 0x3ea02185u, 0x3ea19779u,
    0x3ea30c5du, 0x3ea48034u, 0x3ea5f2fdu, 0x3ea764bbu, 0x3ea8d56cu, 0x3eaa4515u, 0x3eabb3bau, 0x3ead2156u,
    0x3eae8dedu, 0x3eaff984u, 0x3eb16416u, 0x3eb2cdabu, 0x3eb43640u, 0x3eb59dd8u, 0x3eb70476u, 0x3eb86a18u,
    0x3eb9cebfu, 0x3ebb3270u, 0x3ebc952au, 0x3ebdf6f1u, 0x3ebf57c2u, 0x3ec0b7a0u, 0x3ec2168eu, 0x3ec3748du,
    0x3ec4d19du, 0x3ec62dbfu, 0x3ec788f5u, 0x3ec8e33eu, 0x3eca3c9fu, 0x3ecb951au, 0x3eccecacu, 0x3ece4358u,
    0x3ecf991eu, 0x3ed0ee04u, 0x3ed24205u, 0x3ed39524u, 0x3ed4e766u, 0x3ed638c6u, 0x3ed78949u, 0x3ed8d8f1u,
    0x3eda27bdu, 0x3edb75adu, 0x3edcc2c5u, 0x3ede0f04u, 0x3edf5a6du, 0x3ee0a501u, 0x3ee1eebeu, 0x3ee337a7u,
    0x3ee47fbfu, 0x3ee5c702u, 0x3ee70d79u, 0x3ee8531eu, 0x3ee997f4u, 0x3eeadbfbu, 0x3eec1f3au, 0x3eed61abu,
    0x3eeea34fu, 0x3eefe42bu, 0x3ef12441u, 0x3ef2638eu, 0x3ef3a213u, 0x3ef4dfd2u, 0x3ef61ccfu, 0x3ef75906u,
    0x3ef8947au, 0x3ef9cf2du, 0x3efb0921u, 0x3efc4250u, 0x3efd7ac3u, 0x3efeb278u, 0x3effe96fu, 0x3f008fd6u,
    0x3f012a95u, 0x3f01c4f8u, 0x3f025efdu, 0x3f02f8a7u, 0x3f0391f3u, 0x3f042ae4u, 0x3f04c37bu, 0x3f055bb7u,
    0x3f05f397u, 0x3f068b1fu, 0x3f07224cu, 0x3f07b921u, 0x3f084f9eu, 0x3f08e5c2u, 0x3f097b8du, 0x3f0a1100u,
    0x3f0aa61fu, 0x3f0b3ae5u, 0x3f0bcf55u, 0x3f0c6370u, 0x3f0cf735u, 0x3f0d8aa5u, 0x3f0e1dc0u, 0x3f0eb088u,
    0x3f0f42fau, 0x3f0fd51au, 0x3f1066e6u, 0x3f10f860u, 0x3f118987u, 0x3f121a5bu, 0x3f12aadfu, 0x3f133b0fu,
    0x3f13caf0u, 0x3f145a80u, 0x3f14e9c0u, 0x3f1578b0u, 0x3f160750u, 0x3f1695a0u, 0x3f1723a2u, 0x3f17b155u,
    0x3f183ebau, 0x3f18cbd0u, 0x3f19589au, 0x3f19e516u, 0x3f1a7144u, 0x3f1afd27u, 0x3f1b88beu, 0x3f1c1407u,
    0x3f1c9f07u, 0x3f1d29bau, 0x3f1db423u, 0x3f1e3e41u, 0x3f1ec812u, 0x3f1f519du, 0x3f1fdaddu, 0x3f2063d2u,
    0x3f20ec7eu, 0x3f2174e3u, 0x3f21fcfeu, 0x3f2284d2u, 0x3f230c5fu, 0x3f2393a1u, 0x3f241a9fu, 0x3f24a154u,
    0x3f2527c4u, 0x3f25adecu, 0x3f2633ceu, 0x3f26b969u, 0x3f273ec1u, 0x3f27c3d2u, 0x3f28489eu, 0x3f28cd25u,
    0x3f29516au, 0x3f29d569u, 0x3f2a5924u, 0x3f2adc9au, 0x3f2b5fceu, 0x3f2be2c0u, 0x3f2c656du, 0x3f2ce7dau,
    0x3f2d6a01u, 0x3f2debe9u, 0x3f2e6d8eu, 0x3f2eeef3u, 0x3f2f7015u, 0x3f2ff0f6u, 0x3f307197u, 0x3f30f1f8u,
};
__device__ __constant__ uint32_t kRsLogLo[256] = {
    0x00000000u, 0x2dac42f0u, 0x2f310679u, 0x2f70215cu, 0xaff03fc2u, 0xae395a38u, 0x307d5b12u, 0x307af91au,
    0x30678338u, 0x30923d99u, 0x2f7f5ec7u, 0xb08371b2u, 0xaf66916eu, 0x30cc8e3fu, 0x3091971du, 0x2fb6c2d7u,
    0x2d0b153bu, 0x30931c8eu, 0xb175c852u, 0xb15f5ebeu, 0x30c37a3cu, 0xb0cb3722u, 0xb03e79ebu, 0x3153750cu,
    0xb151a94bu, 0xb1784ed3u, 0xafe7325du, 0x30a40676u, 0x3124ad57u, 0xb154f125u, 0xaf2438b8u, 0x3116cb36u,
    0x3162af2eu, 0xb0ddd3a7u, 0x2fedf55eu, 0xb1c35a69u, 0x31cd08e6u, 0x315ce858u, 0x3017b3d4u, 0xb1d75a53u,
    0x3103fea6u, 0x31c647feu, 0xb19e1709u, 0x309b318bu, 0xb166905bu, 0x31534abeu, 0x31343687u, 0xb1967df7u,
    0x2fa793d5u, 0x2f655aa2u, 0x31e19d22u, 0xaeff2116u, 0x31021b21u, 0xb1479500u, 0x31441923u, 0x30a21b51u,
    0x2ff456b8u, 0xb1b82047u, 0xae6a54c7u, 0xaff7d0e4u, 0xb16fe800u, 0xb1bf04a5u, 0xb069398au, 0x3190c18du,
    0x31735345u, 0xb1df63a1u, 0x30d3eee6u, 0xb0d504ddu, 0xb06a868du, 0xb1f55a5au, 0xb088e9b0u, 0x31ecb7b5u,
    0xb0a8706fu, 0xb1ea55fcu, 0xb214b2fbu, 0x304d590du, 0x3227390fu, 0xb119522cu, 0xb2651b52u, 0xb1bd8aeau,
    0xb205459fu, 0xb23abdc9u, 0xb2496660u, 0x311228bdu, 0x31d9ef2du, 0xb262089cu, 0x323de86au, 0xb248762du,
    0xb08f7168u, 0x31828832u, 0xb256782au, 0x311ff619u, 0xb1d2d743u, 0xb0bf0472u, 0xb25f9582u, 0x32784e81u,
    0x310717b3u, 0x326c009du, 0xb2488876u, 0xb1fbffb1u, 0xb17481f5u, 0x3226dd26u, 0xb213aa59u, 0x314d33f9u,
    0x31ab013au, 0x326a793eu, 0x32139c7au, 0x3160f87du, 0x3166c52du, 0x31b6b288u, 0x31f5743du, 0xb26876ddu,
    0x312ef402u, 0xb151890bu, 0x31bba8f5u, 0x30fbd7e2u, 0xb15f540fu, 0xb19be56cu, 0x31a3d163u, 0x31b66174u,
    0x320c1426u, 0xb1a4e96eu, 0x31f6cc5au, 0xb03a57b3u, 0x32621171u, 0x31a26a2bu, 0xb21e81f7u, 0xb25a3f7au,
    0x324bf985u, 0xb1dd48cdu, 0x323e5bb1u, 0xb1ba84c2u, 0xb18cbef6u, 0x31b3161du, 0xb2738879u, 0xb208203au,
    0xb263370au, 0xb1c86194u, 0x32493110u, 0x31736b43u, 0xb0ac7242u, 0xb1a541f9u, 0xb24b252bu, 0x3223f700u,
    0xafcacbb4u, 0x327cd7adu, 0x3190be7eu, 0xb20cde1au, 0x32700ebdu, 0x32262c69u, 0xb1feba18u, 0xb2593a6bu,
    0xb09f1daau, 0x32146d5cu, 0xb1d0727bu, 0xb2717890u, 0xb2029787u, 0xb20a79e0u, 0x30468cc2u, 0xb27ff220u,
    0xb2050f90u, 0x318023ccu, 0x30f8145cu, 0x325be9edu, 0x31cf1e65u, 0xb25c9ea8u, 0x2fafe94au, 0xb2f7a007u,
    0xb1968bc0u, 0x3225cc68u, 0xb2a16d93u, 0xb2c79ba6u, 0x32d1cdf4u, 0xb1e52ebcu, 0xb2ea8caeu, 0xb2f11eb3u,
    0x2f94aa0cu, 0xb2fe6294u, 0x324a3991u, 0xb1325b41u, 0xb2ad2b36u, 0xb2ff8330u, 0x32bd3efcu, 0x32ec43d5u,
    0x31fd357cu, 0x320974c2u, 0x32131335u, 0x31cd73c2u, 0x326cf92eu, 0x32ffda2au, 0x320e2786u, 0xb2031200u,
    0x324e081bu, 0xb2031ed6u, 0x3212556eu, 0x3102df76u, 0xb2482818u, 0x32fc8393u, 0x32131efau, 0x3285430fu,
    0x32e89b12u, 0x3276c0f0u, 0xb29bd4f7u, 0xb1be6fd4u, 0x323891d3u, 0xb23a246cu, 0xb289bfd9u, 0x327612a9u,
    0xb2ab0ef4u, 0x3210ffceu, 0xb23dbc52u, 0x30b28995u, 0x31c73878u, 0x3119b751u, 0x3248e8f7u, 0x31ae1e63u,
    0xb2da9d5eu, 0x323bd7bfu, 0x31ffff0bu, 0xb27119beu, 0x32ef1570u, 0x323d65ecu, 0xb2d6e90cu, 0xb1d7c8c5u,
    0x32c4672cu, 0x32a1f80cu, 0x325739ceu, 0x32667761u, 0xb26c7427u, 0x32b53aabu, 0x318aa239u, 0xb2efd03fu,
    0xb209f827u, 0xb2a291d9u, 0x32619dc8u, 0xb00c05e9u, 0x3236eb77u, 0x32c3026fu, 0xb13f4bc9u, 0x3287a345u,
    0xb29a43a5u, 0xb26ccc90u, 0xb20ccd6cu, 0x32dd40bdu, 0xb1f30317u, 0xb2be90e7u, 0x3239af32u, 0xb19145deu,
    0x32d359f4u, 0x2f9c71deu, 0x325d82edu, 0xb2feb66eu, 0x32b24167u, 0x32723124u, 0xb2b78771u, 0x31523233u,
};

__device__ __forceinline__ float rs_exp_ref(float x) { return (float)exp((double)x); }
__device__ __forceinline__ float rs_log1p_ref(float x) { return (float)log1p((double)x); }

__device__ __forceinline__ void rs_two_sum(float a, float b, float& s, float& e) {
    s = a + b;
    const float bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

__device__ __forceinline__ void rs_two_prod(float a, float b, float& p, float& e) {
    p = a * b;
    e = fmaf(a, b, -p);
}

__device__ __forceinline__ bool rs_settled(float zh, float zl, float rel) {
    const uint32_t u = __float_as_uint(zh);
    const float nb = __uint_as_float(zl < 0.0f ? u - 1u : u + 1u);
    return fabsf(zl) + rel * zh < fabsf(nb - zh) * 0.5f;
}

__device__ __forceinline__ float rs_tab(const uint32_t* t, int i) { return __uint_as_float(t[i]); }

__device__ __forceinline__ bool rs_exp_fast(float xi, float& y) {
    const bool dom = fabsf(xi) <= 87.0f;
    const float x = dom ? xi : 0.0f;
    const float kf = rintf(x * __uint_as_float(0x42b8aa3bu));
    const int k = (int)kf;
    const float c1 = __uint_as_float(0x3c316000u), c2 = __uint_as_float(0x3690bfbfu),
                c3 = __uint_as_float(0xaa630865u);
    const float rh0 = x - kf * c1;
    float ph, pl, rh, rl;
    rs_two_prod(kf, c2, ph, pl);
    rs_two_sum(rh0, -ph, rh, rl);
    rl = rl - (pl + kf * c3);
    rs_two_sum(rh, rl, rh, rl);
    float qh, ql, eh, el;
    rs_two_prod(rh, rh, qh, ql);
    const float t = rh * qh * (0.16666667f + rh * (0.041666668f + rh * 0.008333334f));
    rs_two_sum(rh, 0.5f * qh, eh, el);
    el = el + (t + (0.5f * ql + (rh * rl + rl)));
    const float th = rs_tab(kRsExpHi, k & 63), tl = rs_tab(kRsExpLo, k & 63);
    float p2h, p2l, yh, yl, zh, zl;
    rs_two_prod(th, eh, p2h, p2l);
    rs_two_sum(th, p2h, yh, yl);
    yl = yl + (tl + (p2l + (th * el + tl * eh)));
    rs_two_sum(yh, yl, zh, zl);
    y = ldexpf(zh, k >> 6);
    return dom & rs_settled(zh, zl, 0x1p-43f);
}

__device__ __forceinline__ bool rs_log1p_fast(float xi, float& y) {
    const bool dom = xi >= 0x1p-60f && xi <= 0x1p100f;
    const float x = dom ? xi : 1.0f;
    float uh, ul;
    rs_two_sum(1.0f, x, uh, ul);
    const uint32_t bu = __float_as_uint(uh);
    const int m = (int)(bu >> 23) - 127, j = (int)((bu >> 15) & 255u);
    const float f = __uint_as_float((bu & 0x007fffffu) | 0x3f800000u), r = rs_tab(kRsLogR, j);
    float ph, pl, sh, sl;
    rs_two_prod(f, r, ph, pl);
    rs_two_sum(ph - 1.0f, pl, sh, sl);
    sl = sl + ldexpf(ul, -m) * r;
    rs_two_sum(sh, sl, sh, sl);
    float qh, ql, lh, ll;
    rs_two_prod(sh, sh, qh, ql);
    ql = ql + 2.0f * sh * sl;
    const float p3 = sh * qh *
        (0.33333334f + sh * (-0.25f + sh * (0.2f + sh * (-0.16666667f + sh * 0.14285715f))));
    rs_two_sum(sh, -0.5f * qh, lh, ll);
    ll = ll + (p3 + (sl - 0.5f * ql));
    const float mf = (float)m, l2h = __uint_as_float(0x3f317200u),
                l2l = __uint_as_float(0x35bfbe8eu), l2l2 = __uint_as_float(0x29779abdu);
    float bh, bl, a0, e0, a1, e1, zh, zl;
    rs_two_prod(mf, l2l, bh, bl);
    rs_two_sum(mf * l2h, rs_tab(kRsLogHi, j), a0, e0);
    rs_two_sum(a0, lh, a1, e1);
    const float lo = e1 + (e0 + (ll + (bh + (rs_tab(kRsLogLo, j) + (bl + mf * l2l2)))));
    rs_two_sum(a1, lo, zh, zl);
    y = zh;
    return dom & rs_settled(zh, zl, 0x1p-38f);
}

template <int N>
__device__ __forceinline__ void rs_exp_n(float (&v)[N]) {
    /* Pack unsettled flags into one 32-bit VGPR bitmask instead of N wave32 SGPR bools. */
    uint32_t bad = 0u;
    float y[N];
#pragma unroll 1
    for (int i = 0; i < N; ++i) {
        if (!rs_exp_fast(v[i], y[i])) bad |= (1u << (unsigned)i);
    }
    if (bad != 0u) {
#pragma unroll 1
        for (int i = 0; i < N; ++i) {
            if (bad & (1u << (unsigned)i)) y[i] = rs_exp_ref(v[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = y[i];
}

template <int N>
__device__ __forceinline__ void rs_log1p_n(float (&v)[N]) {
    uint32_t bad = 0u;
    float y[N];
#pragma unroll 1
    for (int i = 0; i < N; ++i) {
        if (!rs_log1p_fast(v[i], y[i])) bad |= (1u << (unsigned)i);
    }
    if (bad != 0u) {
#pragma unroll 1
        for (int i = 0; i < N; ++i) {
            if (bad & (1u << (unsigned)i)) y[i] = rs_log1p_ref(v[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] = y[i];
}

__device__ __forceinline__ unsigned long long rs_rank_key(float rank, int e) {
    uint32_t u = __float_as_uint(rank);
    if (u == 0x80000000u) u = 0u;
    const uint32_t k = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return rank > -INFINITY ? ((unsigned long long)k << 32) | (uint32_t)~e : 0ull;
}

__device__ __forceinline__ unsigned long long rs_wave_max_u64(unsigned long long b) {
    unsigned long long o;
    o = r4d_xor_lane_u64<16>(b); b = b > o ? b : o;
    o = r4d_xor_lane_u64<8>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<4>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<2>(b);  b = b > o ? b : o;
    o = r4d_xor_lane_u64<1>(b);  b = b > o ? b : o;
    return b;
}

template <uint32_t NW>
struct RsScatterLds {
    static constexpr uint32_t kTiles = (kRsMaxExpert + NW * kRsWave - 1u) / (NW * kRsWave);
    float    bias[kRsMaxExpert];
    int32_t  e[kRsScatterSmall];
    int32_t  tk[kRsScatterSmall];
    int32_t  run[kRsScatterSmall];
    int32_t  cnt[kRsMaxExpert + 1];
    int32_t  off[kRsMaxExpert + 1];
    int32_t  wt[kTiles][NW];
    uint16_t pe[kRsMaxProtect];
};

template <uint32_t NW, bool INV>
__device__ __forceinline__ void rs_scatter_place(
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t T, uint32_t n_local, RsScatterLds<NW>& sl, int32_t* __restrict__ inv) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.tk[i] = atomicAdd(&sl.cnt[e], 1);
    }
    __syncthreads();

    int32_t carry = 0;
    for (uint32_t b = 0, t = 0; b < n_local; b += NW * kRsWave, ++t) {
        const uint32_t e = b + tid;
        const int32_t v = (e < n_local) ? sl.cnt[e] : 0;
        const int32_t x = (int32_t)r4d_wave_prefix_u32((uint32_t)v, (int)lane);
        if (lane == 31u) sl.wt[t][wave] = x;
        __syncthreads();
        int32_t below = 0, tot = 0;
#pragma unroll
        for (uint32_t k = 0; k < NW; ++k) {
            const int32_t c = sl.wt[t][k];
            below += (k < wave) ? c : 0;
            tot   += c;
        }
        if (e < n_local) {
            const int32_t o = carry + below + x - v;
            sl.off[e] = o;
            off[e]    = o;
            cnt[e]    = v;
        }
        carry += tot;
    }
    if (tid == 0u) off[n_local] = carry;
    __syncthreads();

    for (uint32_t i = (uint32_t)carry + tid; i < T; i += blockDim.x) sorted[i] = -1;
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e >= 0) sl.run[sl.off[e] + sl.tk[i]] = (int32_t)i;
    }
    __syncthreads();
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const int32_t e = sl.e[i];
        if (e < 0) {
            if constexpr (INV) inv[i] = -1;
            continue;
        }
        const int32_t o = sl.off[e], n = sl.cnt[e];
        int32_t rank = 0;
        for (int32_t k = 0; k < n; ++k) rank += sl.run[o + k] < (int32_t)i;
        sorted[o + rank] = (int32_t)i;
        if constexpr (INV) inv[i] = o + rank;
    }
}

template <int OWN, int SCORE, uint32_t NW, bool INV, class CH>
__global__ __launch_bounds__(NW * kRsWave) void ds41_router_scored_scatter_kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    int32_t* __restrict__ ids, float* __restrict__ weights,
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint16_t* __restrict__ gate, int32_t* __restrict__ inv,
    uint32_t lp_bp, uint32_t ip_wp, uint32_t gp_base,
    uint32_t m_ne, uint32_t nl_k_norm, float factor, RsProtect prot) {
    if constexpr (CH::on) r4d_chain_wait();
    __shared__ RsScatterLds<NW> sl;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const int lp      = (int)(lp_bp >> 16), bp = (int)(lp_bp & 0xffffu);
    const int ip      = (int)(ip_wp >> 16), wp = (int)(ip_wp & 0xffffu);
    const int gp      = (int)(gp_base >> 16), base = (int)(gp_base & 0xffffu);
    const int m       = (int)(m_ne >> 16), ne = (int)(m_ne & 0xffffu);
    const int n_local = (int)(nl_k_norm >> 16);
    const int k       = (int)((nl_k_norm >> 1) & 0x7fffu);
    const int norm    = (int)(nl_k_norm & 1u);
    for (int e = (int)tid; e < n_local; e += (int)(NW * kRsWave)) sl.cnt[e] = 0;
    for (int e = (int)tid; e < ne; e += (int)(NW * kRsWave)) sl.bias[e] = bias[(long)e * bp];
    if (tid < kRsMaxProtect) sl.pe[tid] = prot.e[tid];
    const uint32_t pn = prot.n;
    __syncthreads();

    for (int r = (int)wave; r < m; r += (int)NW) {
        float p[OWN];
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = (int)lane + 32 * i, ec = e < ne ? e : 0;
            const float x = logits[(long)r * lp + ec];
            p[i] = e < ne ? x : 0.0f;
        }
        if constexpr (SCORE == kRsSoftmax) {
            float mx = -INFINITY;
#pragma unroll
            for (int i = 0; i < OWN; ++i)
                if ((int)lane + 32 * i < ne) mx = fmaxf(mx, p[i]);
            mx = r4d_wave_max(mx);
#pragma unroll
            for (int i = 0; i < OWN; ++i)
                p[i] = (int)lane + 32 * i < ne ? (p[i] - mx) : -INFINITY;
            rs_exp_n(p);
#pragma unroll
            for (int i = 0; i < OWN; ++i)
                if ((int)lane + 32 * i >= ne) p[i] = 0.0f;
            float den = 0.0f;
#pragma unroll 1
            for (int i = 0; i < OWN; ++i) {
                const float vi = p[i];
#pragma unroll 1
                for (int l = 0; l < 32; ++l)
                    if (32 * i + l < ne)
                        den += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(vi), l));
            }
#pragma unroll
            for (int i = 0; i < OWN; ++i) p[i] = p[i] / den;
        } else if constexpr (SCORE == kRsSigmoid) {
            float t[OWN];
#pragma unroll
            for (int i = 0; i < OWN; ++i) t[i] = -p[i];
            rs_exp_n(t);
#pragma unroll
            for (int i = 0; i < OWN; ++i) p[i] = 1.0f / (1.0f + t[i]);
        } else {
            /* Single-element loop avoids holding t[OWN] and dual exp+log1p SGPR frames live at once. */
#pragma unroll 1
            for (int i = 0; i < OWN; ++i) {
                const float x = p[i];
                if (x > 20.0f) {
                    p[i] = sqrtf(x);
                } else {
                    float ex, lg;
                    if (!rs_exp_fast(x, ex)) ex = rs_exp_ref(x);
                    if (!rs_log1p_fast(ex, lg)) lg = rs_log1p_ref(ex);
                    p[i] = sqrtf(lg);
                }
            }
        }

        unsigned long long key[OWN];
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const int e = (int)lane + 32 * i;
            key[i] = e < ne ? rs_rank_key(p[i] + sl.bias[e], e) : 0ull;
        }
        unsigned long long below = ~0ull, mine = 0ull;
        for (int j = 0; j < k; ++j) {
            unsigned long long best = 0ull;
#pragma unroll
            for (int i = 0; i < OWN; ++i) {
                const unsigned long long c = key[i] < below ? key[i] : 0ull;
                best = c > best ? c : best;
            }
            best = rs_wave_max_u64(best);
            if ((int)lane == j) mine = best;
            below = best;
        }
        const int e = mine ? (int)~(uint32_t)mine : 0;
        float chosen = 0.0f;
#pragma unroll
        for (int i = 0; i < OWN; ++i) {
            const float v = __shfl(p[i], e & 31, 32);
            if ((e >> 5) == i) chosen = v;
        }
        float total = 0.0f;
        for (int j = 0; j < k; ++j)
            total += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(chosen), j));
        const float mult = norm ? factor / (total + 1e-20f) : factor;
        if ((int)lane < k) {
            ids[(long)r * ip + lane] = e;
            weights[(long)r * wp + lane] = chosen * mult;
            const int loc = e - base;
            sl.e[r * k + (int)lane] =
                (loc >= 0 && loc < n_local) ? rs_sort_place_lds(loc, (uint32_t)n_local, pn, sl.pe) : -1;
        }
        if (gate && lane == 0u) gate[(long)r * gp] = 0x3f80u; /* bf16 1.0f */
    }
    __syncthreads();
    rs_scatter_place<NW, INV>(sorted, off, cnt, (uint32_t)(m * k), (uint32_t)n_local, sl, inv);
    if constexpr (CH::on) r4d_chain_done();
}

}  // namespace

extern "C" int r4d_rad_ds41_router_scored_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 7) return R4D_NO(RAD_E_INVAL);
    const char* sc_str = r4d_gets(a, "score");
    if (!sc_str) return R4D_NO(RAD_E_UNSUPPORTED);
    int score = 0;
    if (!std::strcmp(sc_str, "sqrtsoftplus")) score = kRsSqrtSoftplus;
    else if (!std::strcmp(sc_str, "sigmoid")) score = kRsSigmoid;
    else if (!std::strcmp(sc_str, "softmax")) score = kRsSoftmax;
    else return R4D_NO(RAD_E_UNSUPPORTED);

    const RadTensor* lg     = r4d_opt(a, 0);
    const RadTensor* bias   = r4d_opt(a, 1);
    const RadTensor* ids    = r4d_opt(a, 2);
    const RadTensor* w      = r4d_opt(a, 3);
    const RadTensor* sorted = r4d_opt(a, 4);
    const RadTensor* off    = r4d_opt(a, 5);
    const RadTensor* cnt    = r4d_opt(a, 6);
    const RadTensor* gate   = a->n_t > 7 ? r4d_opt(a, 7) : nullptr;
    const RadTensor* inv    = a->n_t > 8 ? r4d_opt(a, 8) : nullptr;
    if (!lg || !bias || !ids || !w || !sorted || !off || !cnt ||
        !lg->data || !bias->data || !ids->data || !w->data ||
        !sorted->data || !off->data || !cnt->data)
        return R4D_NO(RAD_E_INVAL);

    const long ne   = (long)r4d_geti_or(a, "n_expert", 0);
    const long k    = (long)r4d_geti_or(a, "top_k", 0);
    const long nl   = (long)r4d_geti_or(a, "n_local", ne);
    const long base = (long)r4d_geti_or(a, "expert_base", 0);
    const float factor = (float)r4d_getf(a, "route_scale", 0.0);
    if (lg->dtype != RAD_F32 || bias->dtype != RAD_F32 || ids->dtype != RAD_I32 ||
        w->dtype != RAD_F32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32 || (gate && gate->dtype != RAD_BF16) ||
        (inv && inv->dtype != RAD_I32))
        return R4D_NO(RAD_E_DTYPE);

    if (ne < 1 || ne > (long)kRsMaxExpert || k < 1 || k > 32 || k > ne ||
        !std::isfinite(factor) || factor <= 0.0f ||
        lg->rank != 2 || lg->shape[0] < 1 || lg->shape[1] != ne ||
        bias->rank != 1 || bias->shape[0] != ne ||
        ids->rank != 2 || w->rank != 2 ||
        ids->shape[0] != lg->shape[0] || w->shape[0] != lg->shape[0] ||
        ids->shape[1] != k || w->shape[1] != k ||
        lg->stride[1] != 1 || ids->stride[1] != 1 || w->stride[1] != 1 ||
        lg->stride[0] < ne || ids->stride[0] < k || w->stride[0] < k || bias->stride[0] < 1)
        return R4D_NO(RAD_E_SHAPE);

    const long m = (long)lg->shape[0], T = m * k;
    if (T > (long)kRsScatterSmall || nl < 1 || nl > ne || base < 0 || base + nl > ne ||
        !r4d_contig(sorted) || !r4d_contig(off) || !r4d_contig(cnt) ||
        r4d_numel(sorted) < T || r4d_numel(off) < nl + 1 || r4d_numel(cnt) < nl ||
        (inv && (!r4d_contig(inv) || r4d_numel(inv) < T)))
        return R4D_NO(RAD_E_SHAPE);

    long long grows = 0;
    const long long gp = gate ? r4d_rows_pitch(gate, 1, &grows) : 0;
    if (gate && (gp < 1 || grows < m)) return R4D_NO(RAD_E_SHAPE);

    RsProtect prot{};
    const int prc = rs_protect_of(a, nl, &prot);
    if (prc != RAD_OK) return prc;

    const int norm = (int)(r4d_geti_or(a, "norm", 0) != 0);
    const int nw = m <= 8 ? 8 : (m <= 16 ? 16 : 32);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && r4d_chain_rows_ok(m);

    if (lg->stride[0] > 65535 || bias->stride[0] > 65535 || ids->stride[0] > 65535 ||
        w->stride[0] > 65535 || gp > 65535)
        return R4D_NO(RAD_E_SHAPE);
    const uint32_t lp_bp     = ((uint32_t)lg->stride[0] << 16) | (uint32_t)bias->stride[0];
    const uint32_t ip_wp     = ((uint32_t)ids->stride[0] << 16) | (uint32_t)w->stride[0];
    const uint32_t gp_base   = ((uint32_t)gp << 16) | (uint32_t)base;
    const uint32_t m_ne      = ((uint32_t)m << 16) | (uint32_t)ne;
    const uint32_t nl_k_norm = ((uint32_t)nl << 16) | ((uint32_t)k << 1) | (uint32_t)norm;

#define DS41_RS_GO(OWN, SC, NWV, INVB)                                                             \
    return R4D_CH_EMIT(chain, stream, (ds41_router_scored_scatter_kernel<OWN, SC, NWV, INVB, CH>), \
                       dim3(1), dim3((NWV) * kRsWave), 0,                                          \
                       (const float*)lg->data, (const float*)bias->data,                           \
                       (int32_t*)ids->data, (float*)w->data,                                       \
                       (int32_t*)sorted->data, (int32_t*)off->data, (int32_t*)cnt->data,           \
                       gate ? (uint16_t*)gate->data : (uint16_t*)nullptr,                          \
                       inv ? (int32_t*)inv->data : (int32_t*)nullptr,                              \
                       lp_bp, ip_wp, gp_base, m_ne, nl_k_norm, factor, prot)

#define DS41_RS_I(OWN, SC, NWV)                                                                    \
    do {                                                                                           \
        if (inv) DS41_RS_GO(OWN, SC, NWV, true);                                                   \
        DS41_RS_GO(OWN, SC, NWV, false);                                                           \
    } while (0)

#define DS41_RS_NW(OWN, SC)                                                                        \
    do {                                                                                           \
        if (nw == 8)  DS41_RS_I(OWN, SC, 8u);                                                      \
        if (nw == 16) DS41_RS_I(OWN, SC, 16u);                                                     \
        DS41_RS_I(OWN, SC, 32u);                                                                   \
    } while (0)

#define DS41_RS_OWN(SC)                                                                            \
    do {                                                                                           \
        if (ne <= 128) DS41_RS_NW(4, SC);                                                          \
        if (ne <= 256) DS41_RS_NW(8, SC);                                                          \
        if (ne <= 384) DS41_RS_NW(12, SC);                                                         \
        DS41_RS_NW(16, SC);                                                                        \
    } while (0)

    if (score == kRsSqrtSoftplus) DS41_RS_OWN(kRsSqrtSoftplus);
    if (score == kRsSigmoid)      DS41_RS_OWN(kRsSigmoid);
    DS41_RS_OWN(kRsSoftmax);
#undef DS41_RS_OWN
#undef DS41_RS_NW
#undef DS41_RS_I
#undef DS41_RS_GO
}
