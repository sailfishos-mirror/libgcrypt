/* crc-riscv-zvbc.c - RISC-V vector Zvbc accelerated CRC implementation
 * Copyright (C) 2026 Jussi Kivilinna <jussi.kivilinna@iki.fi>
 *
 * This file is part of Libgcrypt.
 *
 * Libgcrypt is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as
 * published by the Free Software Foundation; either version 2.1 of
 * the License, or (at your option) any later version.
 *
 * Libgcrypt is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this program; if not, see <https://www.gnu.org/licenses/>.
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#include <config.h>

#include "g10lib.h"
#include "simd-common-riscv.h"
#include "bithelp.h"
#include "asm-func-attr.h"

#if defined (__riscv) && (__riscv_xlen == 64) && \
    defined(HAVE_COMPATIBLE_CC_RISCV_VECTOR_INTRINSICS) && \
    defined(HAVE_COMPATIBLE_CC_RISCV_VECTOR_CRYPTO_INTRINSICS)

#include <riscv_vector.h>


/* Vector code uses up to 16 words per register (VLEN=1024, largest
 * supported by QEMU). */
#define MAX_WORDS_M1 16
#define POS_MAX (8 * MAX_WORDS_M1)


/* Each 64-bit word lane W = Wh * x^32 + Wl is multiplied by x^n as
 * Wh * (x^(n+32) mod P) + Wl * (x^n mod P), so that both products fit in
 * 64 bits.  Reflected constants are 33-bit, as reflected carry-less
 * products are one bit short. */
struct crc_vec_consts_s
{
  /* posh[i]: x^(64*p+64) mod P, posl[i]: x^(64*p+32) mod P,
   * where p = POS_MAX - i. */
  u64 posh[POS_MAX + 1];
  u64 posl[POS_MAX + 1];
  /* { floor(x^64 / P(x)), P(x) }; 33-bit-reversed for reflected CRCs. */
  u64 mu;
  u64 poly;
};

/* CRC32 and CRC32RFC1510 */
static const struct crc_vec_consts_s crc32_vec_consts =
{
  { /* posh */
    U64_C(0x1d70e3986), U64_C(0x0c84f001c), U64_C(0x1e18a87da),
    U64_C(0x14acc8ea4), U64_C(0x020f55650), U64_C(0x194c9c53a),
    U64_C(0x161bea4d6), U64_C(0x1771f7762), U64_C(0x00d45bef4),
    U64_C(0x12f32cdea), U64_C(0x14ba47420), U64_C(0x1a44f219e),
    U64_C(0x08c219e9c), U64_C(0x1c83d9016), U64_C(0x0b11134a0),
    U64_C(0x1a93ac3f8), U64_C(0x03701a774), U64_C(0x064efe7c0),
    U64_C(0x102c84a22), U64_C(0x0bef2ab42), U64_C(0x0d3d83188),
    U64_C(0x1cbdc7b4c), U64_C(0x02645f838), U64_C(0x11041c332),
    U64_C(0x068d7e220), U64_C(0x0d70bb1ae), U64_C(0x03af36f3c),
    U64_C(0x0137d027a), U64_C(0x0ecb4451e), U64_C(0x0ce54db04),
    U64_C(0x097253932), U64_C(0x1a0d7f3b8), U64_C(0x0ac81ef72),
    U64_C(0x00ac2d904), U64_C(0x04e06ac22), U64_C(0x1bc728ef2),
    U64_C(0x098482bfc), U64_C(0x1c6fcc516), U64_C(0x0bd59dfe0),
    U64_C(0x04897dc7e), U64_C(0x070d6f258), U64_C(0x136aefab8),
    U64_C(0x17fa6339c), U64_C(0x055b1249a), U64_C(0x02b635f4a),
    U64_C(0x135264948), U64_C(0x145c5c89c), U64_C(0x0fd9ec06e),
    U64_C(0x133212464), U64_C(0x0fd226d14), U64_C(0x1ca3f6d20),
    U64_C(0x00810ad8c), U64_C(0x103199ea6), U64_C(0x180ff609a),
    U64_C(0x0762ac0ba), U64_C(0x181704420), U64_C(0x1a2307c32),
    U64_C(0x0a9c01dde), U64_C(0x1799e3b2a), U64_C(0x10d2a0954),
    U64_C(0x1225a7c80), U64_C(0x15f960680), U64_C(0x1e9177210),
    U64_C(0x1b74ed36c), U64_C(0x0e4e45610), U64_C(0x11cfd42e0),
    U64_C(0x0e57be23c), U64_C(0x09ea69e7c), U64_C(0x1b3c1dee8),
    U64_C(0x1156286b0), U64_C(0x1793db31c), U64_C(0x1060c27a2),
    U64_C(0x09eaa8e08), U64_C(0x166931176), U64_C(0x16b163e06),
    U64_C(0x036db8220), U64_C(0x04b7955d2), U64_C(0x11b1e255e),
    U64_C(0x1664475d2), U64_C(0x141eb9150), U64_C(0x00c1bd370),
    U64_C(0x16e5a5678), U64_C(0x00149f5ee), U64_C(0x189917c14),
    U64_C(0x079a715da), U64_C(0x1129d5f18), U64_C(0x04bd56e78),
    U64_C(0x0da2f79e4), U64_C(0x119a5def2), U64_C(0x0f8d22c1a),
    U64_C(0x0c0586e28), U64_C(0x1fb43b9f4), U64_C(0x110a4b42c),
    U64_C(0x0104538ce), U64_C(0x0fcda35ec), U64_C(0x0ed5b10cc),
    U64_C(0x1a7b9e7a6), U64_C(0x1d888fe22), U64_C(0x027d0443c),
    U64_C(0x11fa59a78), U64_C(0x08f739cb4), U64_C(0x0d63a56a6),
    U64_C(0x1a84efc4a), U64_C(0x0523d48c4), U64_C(0x067f79476),
    U64_C(0x0c56d9496), U64_C(0x105c05c5e), U64_C(0x0f09a54ac),
    U64_C(0x1c2e4669a), U64_C(0x01d5dce44), U64_C(0x072d2649a),
    U64_C(0x1b6a90298), U64_C(0x07d657a10), U64_C(0x1af77fcd4),
    U64_C(0x0019866e8), U64_C(0x0c64ac0b8), U64_C(0x1aeeec0dc),
    U64_C(0x1cb6b2570), U64_C(0x18172a68e), U64_C(0x08e42b13e),
    U64_C(0x0653d9822), U64_C(0x111a288ce), U64_C(0x1b2bdfa4c),
    U64_C(0x02a283862), U64_C(0x14e01d2d4), U64_C(0x1dac4fb5c),
    U64_C(0x065673b46), U64_C(0x140d44a2e), U64_C(0x163cd6124)
  },
  { /* posl */
    U64_C(0x123e0f72e), U64_C(0x0bbf2f6d6), U64_C(0x103958e54),
    U64_C(0x0f1996890), U64_C(0x13ed97174), U64_C(0x09dbdc100),
    U64_C(0x118dbad1c), U64_C(0x1ee0a9356), U64_C(0x06614cd66),
    U64_C(0x0d8af8e46), U64_C(0x0c24a8e7a), U64_C(0x0688a110e),
    U64_C(0x07736b28e), U64_C(0x15ac7f202), U64_C(0x181e9d524),
    U64_C(0x099cce860), U64_C(0x192a86400), U64_C(0x09a1b53c8),
    U64_C(0x1351239c2), U64_C(0x05b7fdd0a), U64_C(0x0a85df11e),
    U64_C(0x10a3acada), U64_C(0x03d1e7612), U64_C(0x087441142),
    U64_C(0x1491a62ec), U64_C(0x000eba0c8), U64_C(0x1c258d4b2),
    U64_C(0x0ef82aa68), U64_C(0x177c43c20), U64_C(0x12c713e74),
    U64_C(0x1ac9a5d8c), U64_C(0x14501bf02), U64_C(0x01423c53a),
    U64_C(0x01d6708a0), U64_C(0x0181a0c74), U64_C(0x1e5add824),
    U64_C(0x1f369939c), U64_C(0x155721c58), U64_C(0x04974ce84),
    U64_C(0x03f9e9356), U64_C(0x09fab948c), U64_C(0x0e95c7216),
    U64_C(0x00b66d57e), U64_C(0x0712510f0), U64_C(0x16ff787da),
    U64_C(0x1036009b0), U64_C(0x1bde93904), U64_C(0x0b84ffa9c),
    U64_C(0x0fbca503a), U64_C(0x0c352f6de), U64_C(0x1e9475b92),
    U64_C(0x09d842b80), U64_C(0x13fc7b2f2), U64_C(0x1ee1c26de),
    U64_C(0x1b9504622), U64_C(0x0e0575528), U64_C(0x16df434ca),
    U64_C(0x021aa2b26), U64_C(0x05a6413ee), U64_C(0x02586d334),
    U64_C(0x1ee6aad30), U64_C(0x0db3935ea), U64_C(0x11eb18136),
    U64_C(0x0a55d1514), U64_C(0x01072db28), U64_C(0x1d741f35c),
    U64_C(0x0398e2ff2), U64_C(0x1cf247394), U64_C(0x119adc226),
    U64_C(0x145972f08), U64_C(0x144c76d92), U64_C(0x1b631f204),
    U64_C(0x0ad0d2bb2), U64_C(0x0cd669a40), U64_C(0x13484efdc),
    U64_C(0x0f9d9c7ee), U64_C(0x04b700aa8), U64_C(0x0eea395c4),
    U64_C(0x150fc8004), U64_C(0x04470ac44), U64_C(0x1f79525b0),
    U64_C(0x0d31343ea), U64_C(0x07eaed122), U64_C(0x09b9bdbd0),
    U64_C(0x11e6a95a2), U64_C(0x12af2c15a), U64_C(0x1ad568056),
    U64_C(0x1c712203a), U64_C(0x00e9bd5cc), U64_C(0x115b87256),
    U64_C(0x032b0733c), U64_C(0x0ff6f2fc2), U64_C(0x1f7228078),
    U64_C(0x1aaa44c18), U64_C(0x0a749e894), U64_C(0x16269a506),
    U64_C(0x11542778a), U64_C(0x1322d1430), U64_C(0x1db06f64c),
    U64_C(0x1c47d2a9c), U64_C(0x19159bb02), U64_C(0x125f17dfc),
    U64_C(0x1b35adb0e), U64_C(0x1e7146aac), U64_C(0x1821d8bc0),
    U64_C(0x12e958ac4), U64_C(0x1816ab61c), U64_C(0x10aae2566),
    U64_C(0x0e3543be0), U64_C(0x14b57d3f0), U64_C(0x1fdc60a7c),
    U64_C(0x03f41287a), U64_C(0x1e88ef372), U64_C(0x14a7fe880),
    U64_C(0x1ea89367e), U64_C(0x1d7cfc6ac), U64_C(0x0df068dc2),
    U64_C(0x18cb44e58), U64_C(0x1c7569e54), U64_C(0x0ae0b5394),
    U64_C(0x154442bd4), U64_C(0x1c6e41596), U64_C(0x03db1ecdc),
    U64_C(0x174359406), U64_C(0x0f1da05aa), U64_C(0x15a546366),
    U64_C(0x1751997d0), U64_C(0x0ccaa009e), U64_C(0x1db710640)
  },
  U64_C(0x1f7011641), U64_C(0x1db710641)
};

/* CRC24RFC2440 */
static const struct crc_vec_consts_s crc24rfc2440_vec_consts =
{
  { /* posh */
    U64_C(0x04d2acc00), U64_C(0x0ae96cc00), U64_C(0x0cc267d00),
    U64_C(0x01bf4fc00), U64_C(0x060335700), U64_C(0x07d474900),
    U64_C(0x04cbae600), U64_C(0x038d48b00), U64_C(0x06c151100),
    U64_C(0x0322a2600), U64_C(0x0369a9b00), U64_C(0x0066c0e00),
    U64_C(0x0e0858c00), U64_C(0x077782600), U64_C(0x0a281b700),
    U64_C(0x0b925ce00), U64_C(0x0ce38cb00), U64_C(0x07a3ef100),
    U64_C(0x0ddde0d00), U64_C(0x0075fb100), U64_C(0x0846c9400),
    U64_C(0x02c405e00), U64_C(0x0f0e41300), U64_C(0x0dff6b100),
    U64_C(0x0a3d45100), U64_C(0x00a246800), U64_C(0x094308e00),
    U64_C(0x00cd3bd00), U64_C(0x08e92b800), U64_C(0x028f0f200),
    U64_C(0x0688d6000), U64_C(0x08426e200), U64_C(0x0f462fd00),
    U64_C(0x0f98e4f00), U64_C(0x0c32ae100), U64_C(0x0b938cd00),
    U64_C(0x05303ec00), U64_C(0x060b10b00), U64_C(0x001749000),
    U64_C(0x022768800), U64_C(0x0dd018800), U64_C(0x0ae6ff000),
    U64_C(0x08a40e000), U64_C(0x07fca1400), U64_C(0x02df14800),
    U64_C(0x0570c4e00), U64_C(0x064b77e00), U64_C(0x039c16000),
    U64_C(0x0ff6da300), U64_C(0x060c70300), U64_C(0x001fd6200),
    U64_C(0x072210100), U64_C(0x01eda1700), U64_C(0x0a0410400),
    U64_C(0x025d51600), U64_C(0x0126ab000), U64_C(0x028ffb900),
    U64_C(0x027027b00), U64_C(0x03e261000), U64_C(0x0994fc300),
    U64_C(0x0c2f9af00), U64_C(0x0bd7e1f00), U64_C(0x0cde91500),
    U64_C(0x0b5148b00), U64_C(0x0e0898500), U64_C(0x052938700),
    U64_C(0x082c92000), U64_C(0x0f9877000), U64_C(0x0bbceeb00),
    U64_C(0x019a31200), U64_C(0x0f5471300), U64_C(0x09c60b000),
    U64_C(0x0f1748200), U64_C(0x0670d0d00), U64_C(0x0be852700),
    U64_C(0x0fe009f00), U64_C(0x01cbcd300), U64_C(0x04d1f7d00),
    U64_C(0x0ed7bf200), U64_C(0x09dc76b00), U64_C(0x0f2c10d00),
    U64_C(0x0d2855f00), U64_C(0x0ce33ff00), U64_C(0x019db9300),
    U64_C(0x02c3afc00), U64_C(0x05cca5100), U64_C(0x0fff9ad00),
    U64_C(0x0abb8c300), U64_C(0x01bf95400), U64_C(0x070eaab00),
    U64_C(0x0d30d9100), U64_C(0x01adf9800), U64_C(0x06a624b00),
    U64_C(0x0c24a0100), U64_C(0x034975b00), U64_C(0x09331a900),
    U64_C(0x009e45400), U64_C(0x0a79dfd00), U64_C(0x04e765c00),
    U64_C(0x081cff200), U64_C(0x0900ffd00), U64_C(0x02049d000),
    U64_C(0x0b9b0cd00), U64_C(0x05c884c00), U64_C(0x0d53fc500),
    U64_C(0x002fed600), U64_C(0x09a03ad00), U64_C(0x0e0773900),
    U64_C(0x096992500), U64_C(0x0b1653200), U64_C(0x0a4158600),
    U64_C(0x0ce7e3900), U64_C(0x08a322000), U64_C(0x02e6a9100),
    U64_C(0x0fd99d400), U64_C(0x054e2ed00), U64_C(0x06d688300),
    U64_C(0x09f23d400), U64_C(0x0e84f6300), U64_C(0x0ae2a4900),
    U64_C(0x01f428700), U64_C(0x0467d2400), U64_C(0x06c1c3500),
    U64_C(0x05b703800), U64_C(0x066dd1f00), U64_C(0x09d89a200),
    U64_C(0x02c8c9d00), U64_C(0x064e4d700), U64_C(0x0d9fe8c00)
  },
  { /* posl */
    U64_C(0x05d033900), U64_C(0x0877f7100), U64_C(0x01303be00),
    U64_C(0x05f2e8900), U64_C(0x00e7de700), U64_C(0x00cd54b00),
    U64_C(0x0518d7100), U64_C(0x083eac700), U64_C(0x045652800),
    U64_C(0x0e1daee00), U64_C(0x03a315900), U64_C(0x03a569d00),
    U64_C(0x042d1a400), U64_C(0x0e7f21100), U64_C(0x05315ca00),
    U64_C(0x036f0a800), U64_C(0x057264a00), U64_C(0x06502f300),
    U64_C(0x0a5ee3e00), U64_C(0x03c446700), U64_C(0x021847c00),
    U64_C(0x0c3e59300), U64_C(0x012b52800), U64_C(0x07aaaeb00),
    U64_C(0x0e2aed200), U64_C(0x086909300), U64_C(0x0fb3f6f00),
    U64_C(0x0cc81e000), U64_C(0x092739e00), U64_C(0x0efe88100),
    U64_C(0x0fb60f600), U64_C(0x0cf988e00), U64_C(0x0b6c9ac00),
    U64_C(0x0e9ea3b00), U64_C(0x0e7cb8400), U64_C(0x007d16900),
    U64_C(0x0d0713f00), U64_C(0x0b852f000), U64_C(0x0f32b2500),
    U64_C(0x0d7eeb500), U64_C(0x003b1ce00), U64_C(0x0d832a500),
    U64_C(0x085b33700), U64_C(0x01a405700), U64_C(0x07dca7500),
    U64_C(0x0a71f1f00), U64_C(0x0406c8700), U64_C(0x074934300),
    U64_C(0x015f38400), U64_C(0x037532e00), U64_C(0x0af8a8b00),
    U64_C(0x06751fb00), U64_C(0x0e53acf00), U64_C(0x0d7dade00),
    U64_C(0x071d21c00), U64_C(0x04e5c3100), U64_C(0x09a12d600),
    U64_C(0x0e53afc00), U64_C(0x0a8360f00), U64_C(0x030d49400),
    U64_C(0x088cdc000), U64_C(0x0f0e60c00), U64_C(0x030f8c600),
    U64_C(0x069606b00), U64_C(0x08a6d2600), U64_C(0x03e623400),
    U64_C(0x0a3222300), U64_C(0x05f5d1700), U64_C(0x06cfc5100),
    U64_C(0x091efcb00), U64_C(0x094ebd100), U64_C(0x0ea1e9300),
    U64_C(0x0a0164b00), U64_C(0x0104a4f00), U64_C(0x010c25700),
    U64_C(0x0b8bc1d00), U64_C(0x0e040cb00), U64_C(0x0b5251300),
    U64_C(0x0b9704f00), U64_C(0x096334900), U64_C(0x0fbf42a00),
    U64_C(0x030361c00), U64_C(0x0f8b5df00), U64_C(0x07d8da700),
    U64_C(0x03c1eb500), U64_C(0x091f50f00), U64_C(0x0155da200),
    U64_C(0x0c49f9900), U64_C(0x00a171c00), U64_C(0x0772ea800),
    U64_C(0x0b72e1600), U64_C(0x08cdef000), U64_C(0x0954e2c00),
    U64_C(0x0c0684800), U64_C(0x0d3c92100), U64_C(0x0dbce7d00),
    U64_C(0x021342700), U64_C(0x05d2b6300), U64_C(0x01dfee700),
    U64_C(0x01d585600), U64_C(0x0ac28ba00), U64_C(0x077677400),
    U64_C(0x0413f8000), U64_C(0x05ac9cd00), U64_C(0x06284a300),
    U64_C(0x07a80b600), U64_C(0x030d4d900), U64_C(0x0af0d5900),
    U64_C(0x0de9f8c00), U64_C(0x0abe9b000), U64_C(0x0625d7c00),
    U64_C(0x060522400), U64_C(0x0aee5d500), U64_C(0x01a43ea00),
    U64_C(0x011bda100), U64_C(0x0fe072900), U64_C(0x0bdacc400),
    U64_C(0x07d79ca00), U64_C(0x08669bd00), U64_C(0x0a38dea00),
    U64_C(0x008289a00), U64_C(0x074b44a00), U64_C(0x06708e300),
    U64_C(0x06e7a2c00), U64_C(0x0674e1800), U64_C(0x0911cf100),
    U64_C(0x0c4b14d00), U64_C(0x0fd7e0c00), U64_C(0x0864cfb00)
  },
  U64_C(0x1f845fe24), U64_C(0x1864cfb00)
};


#define CRC_LMUL m1
#include "crc-riscv-zvbc.h"

#define CRC_LMUL m2
#include "crc-riscv-zvbc.h"

#define CRC_LMUL m4
#include "crc-riscv-zvbc.h"

static ASM_FUNC_ATTR_INLINE vuint64m1_t
bulk_m4x2 (u64 crcw, const byte *buf, size_t nwords, size_t n,
	   const struct crc_vec_consts_s *k, int refl)
{
  vuint64m4_t acc0, acc1;
  u64 kh = k->posl[POS_MAX - 2 * n];
  u64 kl = k->posh[POS_MAX - 2 * n + 1];

  acc0 = load_words_m4 (buf, n, refl);
  acc1 = load_words_m4 (buf + n * 8, n, refl);
  acc0 = __riscv_vxor_vx_u64m4_tu (acc0, acc0, crcw, 1);
  buf += 2 * n * 8;
  nwords -= 2 * n;

  while (nwords >= 2 * n)
    {
      vuint64m4_t data0 = load_words_m4 (buf, n, refl);
      vuint64m4_t data1 = load_words_m4 (buf + n * 8, n, refl);
      buf += 2 * n * 8;
      nwords -= 2 * n;
      acc0 = __riscv_vxor_vv_u64m4 (mul_vx_m4 (acc0, kh, kl, n, refl),
				    data0, n);
      acc1 = __riscv_vxor_vv_u64m4 (mul_vx_m4 (acc1, kh, kl, n, refl),
				    data1, n);
    }

  kh = k->posl[POS_MAX - n];
  kl = k->posh[POS_MAX - n + 1];
  acc0 = __riscv_vxor_vv_u64m4 (mul_vx_m4 (acc0, kh, kl, n, refl), acc1, n);

  while (nwords >= n)
    {
      vuint64m4_t data = load_words_m4 (buf, n, refl);
      buf += n * 8;
      nwords -= n;
      acc0 = __riscv_vxor_vv_u64m4 (mul_vx_m4 (acc0, kh, kl, n, refl),
				    data, n);
    }

  return finish_m4 (acc0, n, buf, nwords, k, refl);
}

/* Append 1 to 7 bytes to 's' (congruent to message * x^32).  */
static ASM_FUNC_ATTR_INLINE vuint64m1_t
partial_word (vuint64m1_t s, const byte *buf, size_t nbytes,
	      const struct crc_vec_consts_s *k, int refl)
{
  size_t sh = 64 - 8 * nbytes;
  vuint64m1_t t, zh, zl;

  t = __riscv_vreinterpret_v_u8m1_u64m1 (
	__riscv_vle8_v_u8m1_tu (__riscv_vmv_v_x_u8m1 (0, 8), buf, nbytes));
  if (refl)
    {
      zh = __riscv_vxor_vv_u64m1 (s, __riscv_vsll_vx_u64m1 (t, 32, 1), 1);
      zh = __riscv_vsll_vx_u64m1 (zh, sh, 1);
      zl = __riscv_vsrl_vx_u64m1 (__riscv_vsll_vx_u64m1 (t, sh, 1), 32, 1);
      zl = __riscv_vxor_vv_u64m1 (zl, __riscv_vsrl_vx_u64m1 (s, 8 * nbytes, 1),
				  1);
    }
  else
    {
      t = __riscv_vrev8_v_u64m1 (t, 1);
      zh = __riscv_vxor_vv_u64m1 (s, __riscv_vsrl_vx_u64m1 (t, 32, 1), 1);
      zh = __riscv_vsrl_vx_u64m1 (zh, sh, 1);
      zl = __riscv_vsll_vx_u64m1 (__riscv_vsrl_vx_u64m1 (t, sh, 1), 32, 1);
      zl = __riscv_vxor_vv_u64m1 (zl, __riscv_vsll_vx_u64m1 (s, 8 * nbytes, 1),
				  1);
    }

  zh = mul_vx_m1 (zh, k->posl[POS_MAX - 1], k->posh[POS_MAX], 1, refl);
  return __riscv_vxor_vv_u64m1 (zh, zl, 1);
}

static ASM_FUNC_ATTR_INLINE u32
barrett_reduce (vuint64m1_t v, const struct crc_vec_consts_s *k, int refl)
{
  vuint64m1_t t;

  if (refl)
    {
      t = __riscv_vclmul_vx_u64m1 (v, k->mu, 1);
      t = __riscv_vand_vx_u64m1 (t, 0xffffffffU, 1);
      t = __riscv_vclmul_vx_u64m1 (t, k->poly, 1);
      t = __riscv_vxor_vv_u64m1 (t, v, 1);
      return __riscv_vmv_x_s_u64m1_u64 (__riscv_vsrl_vx_u64m1 (t, 32, 1));
    }
  else
    {
      t = __riscv_vand_vx_u64m1 (v, ~(u64)0xffffffffU, 1);
      t = __riscv_vclmulh_vx_u64m1 (t, k->mu, 1);
      t = __riscv_vclmul_vx_u64m1 (t, k->poly, 1);
      t = __riscv_vxor_vv_u64m1 (t, v, 1);
      return _gcry_bswap32 (__riscv_vmv_x_s_u64m1_u64 (t));
    }
}

static ASM_FUNC_ATTR_INLINE void
do_crc (u32 *pcrc, const byte *buf, size_t inlen,
	const struct crc_vec_consts_s *k, int refl)
{
  size_t nwords = inlen / 8;
  size_t n4 = __riscv_vsetvl_e64m4 (4 * MAX_WORDS_M1);
  size_t n2 = n4 / 2;
  size_t n1 = n4 / 4;
  u64 crcw = refl ? *pcrc : (u64)_gcry_bswap32 (*pcrc) << 32;
  vuint64m1_t s;

  if (nwords >= 2 * n4)
    s = bulk_m4x2 (crcw, buf, nwords, n4, k, refl);
  else if (nwords >= n4)
    s = bulk_m4 (crcw, buf, nwords, n4, k, refl);
  else if (nwords >= n2)
    s = bulk_m2 (crcw, buf, nwords, n2, k, refl);
  else if (nwords >= n1)
    s = bulk_m1 (crcw, buf, nwords, n1, k, refl);
  else if (nwords)
    {
      vuint64m1_t t = load_words_m1 (buf, nwords, refl);
      t = __riscv_vxor_vx_u64m1_tu (t, t, crcw, 1);
      t = mul_pos_m1 (t, k, POS_MAX + 1 - nwords, nwords, refl);
      s = __riscv_vredxor_vs_u64m1_u64m1 (t, __riscv_vmv_v_x_u64m1 (0, 1),
					  nwords);
    }
  else
    {
      s = __riscv_vmv_v_x_u64m1 (refl ? (u64)*pcrc << 32
				      : _gcry_bswap32 (*pcrc), 1);
    }

  if (inlen & 7)
    s = partial_word (s, buf + (inlen & ~(size_t)7), inlen & 7, k, refl);

  *pcrc = barrett_reduce (s, k, refl);
}

void ASM_FUNC_ATTR_NOINLINE
_gcry_crc32_riscv_zvbc (u32 *pcrc, const byte *inbuf, size_t inlen)
{
  if (!inlen)
    return;

  do_crc (pcrc, inbuf, inlen, &crc32_vec_consts, 1);
}

void ASM_FUNC_ATTR_NOINLINE
_gcry_crc24rfc2440_riscv_zvbc (u32 *pcrc, const byte *inbuf, size_t inlen)
{
  if (!inlen)
    return;

  do_crc (pcrc, inbuf, inlen, &crc24rfc2440_vec_consts, 0);
}

#endif
