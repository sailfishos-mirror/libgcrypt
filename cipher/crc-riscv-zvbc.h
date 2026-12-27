/* crc-riscv-zvbc.h - RISC-V vector Zvbc CRC LMUL template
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

/* Included once for each variant with CRC_LMUL set.  */

#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)

#define FN(name) CAT(name##_, CRC_LMUL)
#define V(name) CAT(__riscv_##name##_u64, CRC_LMUL)
#define V8(name) CAT(__riscv_##name##_u8, CRC_LMUL)
#define VEC_T CAT(CAT(vuint64, CRC_LMUL), _t)

static ASM_FUNC_ATTR_INLINE VEC_T
FN(load_words) (const byte *p, size_t vl, int refl)
{
  VEC_T w;

#ifdef RVV_UNALIGNED_NOT_ALLOWED
  w = V(vreinterpret) (V8(vle8_v) (p, vl * 8));
#else
  w = V(vle64_v) ((const void *)p, vl);
#endif

  return refl ? w : __riscv_vrev8 (w, vl);
}

static ASM_FUNC_ATTR_INLINE VEC_T
FN(high_half) (VEC_T w, size_t vl, int refl)
{
  return refl ? __riscv_vand (w, 0xffffffffU, vl) : __riscv_vsrl (w, 32, vl);
}

static ASM_FUNC_ATTR_INLINE VEC_T
FN(low_half) (VEC_T w, size_t vl, int refl)
{
  return refl ? __riscv_vsrl (w, 32, vl) : __riscv_vand (w, 0xffffffffU, vl);
}

static ASM_FUNC_ATTR_INLINE VEC_T
FN(mul_vx) (VEC_T w, u64 kh, u64 kl, size_t vl, int refl)
{
  VEC_T h = FN(high_half) (w, vl, refl);
  VEC_T l = FN(low_half) (w, vl, refl);

  h = __riscv_vclmul (h, kh, vl);
  l = __riscv_vclmul (l, kl, vl);
  return __riscv_vxor (h, l, vl);
}

static ASM_FUNC_ATTR_INLINE VEC_T
FN(mul_pos) (VEC_T w, const struct crc_vec_consts_s *k, size_t idx,
	     size_t vl, int refl)
{
  VEC_T kh = V(vle64_v) (&k->posh[idx], vl);
  VEC_T kl = V(vle64_v) (&k->posl[idx], vl);
  VEC_T h = FN(high_half) (w, vl, refl);
  VEC_T l = FN(low_half) (w, vl, refl);

  h = __riscv_vclmul (h, kh, vl);
  l = __riscv_vclmul (l, kl, vl);
  return __riscv_vxor (h, l, vl);
}

/* Fold 'n' word lanes of 'acc' and 'r' remaining input words to one word
 * congruent to message * x^32. */
static ASM_FUNC_ATTR_INLINE vuint64m1_t
FN(finish) (VEC_T acc, size_t n, const byte *buf, size_t r,
	    const struct crc_vec_consts_s *k, int refl)
{
  VEC_T s = FN(mul_pos) (acc, k, POS_MAX + 1 - n - r, n, refl);

  if (r)
    {
      VEC_T t = FN(load_words) (buf, r, refl);
      t = FN(mul_pos) (t, k, POS_MAX + 1 - r, r, refl);
      s = __riscv_vxor_tu (s, s, t, r);
    }

  return __riscv_vredxor (s, __riscv_vmv_v_x_u64m1 (0, 1), n);
}

static ASM_FUNC_ATTR_INLINE vuint64m1_t
FN(bulk) (u64 crcw, const byte *buf, size_t nwords, size_t n,
	  const struct crc_vec_consts_s *k, int refl)
{
  u64 kh = k->posl[POS_MAX - n];
  u64 kl = k->posh[POS_MAX - n + 1];
  VEC_T acc;

  acc = FN(load_words) (buf, n, refl);
  acc = __riscv_vxor_tu (acc, acc, crcw, 1);
  buf += n * 8;
  nwords -= n;

  while (nwords >= n)
    {
      VEC_T data = FN(load_words) (buf, n, refl);
      buf += n * 8;
      nwords -= n;
      acc = __riscv_vxor (FN(mul_vx) (acc, kh, kl, n, refl), data, n);
    }

  return FN(finish) (acc, n, buf, nwords, k, refl);
}

#undef VEC_T
#undef V8
#undef V
#undef FN
#undef CAT
#undef CAT_
#undef CRC_LMUL
