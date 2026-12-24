#pragma once

// Bread's NNUE kernels use the AVX2 intrinsic API. On AArch64, SIMDe maps
// that API onto native NEON operations. The optional DotProd target below
// specializes the hottest byte-dot-product operation with ARM SDOT.
#if defined(__aarch64__) || defined(_M_ARM64)
    #ifndef SIMDE_ENABLE_NATIVE_ALIASES
        #define SIMDE_ENABLE_NATIVE_ALIASES
    #endif
    #include <arm_neon.h>
    #include <simde/x86/avx2.h>
    #define USE_AVX2
#elif defined(__AVX512F__)
    #define USE_AVX512
    #define HAS_VNNI512 __AVX512VNNI__
    #include <immintrin.h>
#elif defined(__AVX2__)
    #define USE_AVX2
    // #define HAS_VNNI256 __AVXVNNI__
    #include <immintrin.h>
#else
    #error "Bread requires AVX2/AVX-512 on x86 or AArch64 NEON via SIMDe."
#endif

#ifdef USE_AVX512
    using vec_int8 = __m512i;
    using vec_uint8 = __m512i;
    using vec_int16 = __m512i;
    using vec_uint16 = __m512i;
    using vec_int32 = __m512i;
    using vec_uint32 = __m512i;

    inline vec_int8 setzero_epi8() {
        return _mm512_setzero_si512();
    }

    inline vec_int16 setzero_epi16() {
        return _mm512_setzero_si512();
    }

    inline vec_int32 setzero_epi32() {
        return _mm512_setzero_si512();
    }

    inline vec_int16 set1_epi16(int i) {
        return _mm512_set1_epi16(i);
    }

    inline vec_int32 set1_epi32(int i) {
        return _mm512_set1_epi32(i);
    }

    inline vec_int8 load_epi8(int8_t* ptr) {
        return _mm512_loadu_si512((const __m256i*)ptr);
    }

    inline vec_int16 load_epi16(int16_t* ptr) {
        return _mm512_loadu_si512((const __m256i*)ptr);
    }

    inline vec_int32 load_epi32(int32_t* ptr) {
        return _mm512_loadu_si512((const __m256i*)ptr);
    }

    inline void store_epi8(int8_t* ptr, vec_int8 v) {
        _mm512_storeu_si512((__m256i*)ptr, v);
    }

    inline void storeu_epi8(uint8_t* ptr, vec_uint8 v) {
        _mm512_storeu_si512((__m256i*)ptr, v);
    }

    inline void store_epi16(int16_t* ptr, vec_int16 v) {
        _mm512_storeu_si512((__m256i*)ptr, v);
    }

    inline void store_epi32(int32_t* ptr, vec_int32 v) {
        _mm512_storeu_si512((__m256i*)ptr, v);
    }

    inline vec_int8 packs_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm512_packs_epi16(v1, v2);
    }

    inline vec_int16 packs_epi32(vec_int32 v1, vec_int32 v2) {
        return _mm512_packs_epi32(v1, v2);
    }

    inline vec_int8 packus_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm512_packus_epi16(v1, v2);
    }

    inline vec_int16 packus_epi32(vec_int32 v1, vec_int32 v2) {
        return _mm512_packus_epi32(v1, v2);
    }

    inline vec_int8 max_epi8(vec_int8 v1, vec_int8 v2) {
        return _mm512_max_epi8(v1, v2);
    }

    inline vec_int16 max_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm512_max_epi16(v1, v2);
    }

    inline vec_int16 min_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm512_min_epi16(v1, v2);
    }

    inline vec_int16 add_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm512_add_epi16(v1, v2);
    }

    inline vec_int32 add_epi32(vec_int32 v1, vec_int32 v2) {
        return _mm512_add_epi32(v1, v2);
    }

    inline vec_int16 sub_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm512_sub_epi16(v1, v2);
    }

    inline vec_int32 madd_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm512_madd_epi16(v1, v2);
    }

    inline vec_int16 mullo_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm512_mullo_epi16(v1, v2);
    }
    
    inline vec_int16 mulhi_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm512_mulhi_epi16(v1, v2);
    }

    inline vec_int16 slli_epi16(vec_int16 v, int i) {
        return _mm512_slli_epi16(v, i);
    }

    inline vec_int32 srai_epi32(vec_int32 v, int i) {
        return _mm512_srai_epi32(v, i);
    }

    inline __m256 cvtsepi32_epi16(vec_int32 v) {
        return _mm512_cvtsepi32_epi16(v);
    }
    

    #ifdef HAS_VNNI512
        inline vec_int32 dpbusd_epi32(vec_int32 sum, vec_int8 v1, vec_int8 v2) {
            return _mm512_dpbusd_epi32(sum, v1, v2);
        }
    #else
        inline vec_int32 dpbusd_epi32(vec_int32 sum, vec_int8 v1, vec_int8 v2) {
            const vec_int16 prod = maddubs_epi16(v1, v2);
            return add_epi32(sum, madd_epi16(prod, set1_epi16(1)));
        }
    #endif

    // defined when USE_AVX512 only:

    inline int reduce1_epi32(vec_int32 v) {
        return _mm512_reduce_add_epi32(v);
    }

    inline vec_int8 permutexvar_epi32(vec_int8 mask, vec_int8 v) {
        return _mm512_permutexvar_epi32(mask, v);
    }

    inline __mmask16 nonzero_mask_epi32(vec_int32 v) {
        return _mm512_cmpneq_epi32_mask(v, _mm512_setzero_si512());
    }

    using vec_int16_half = __m256i;

    inline vec_int16_half min_epi16_half(vec_int16_half a, vec_int16_half b) {
        return _mm256_min_epi16(a, b);
    }

    inline vec_int16_half max_epi16_half(vec_int16_half a, vec_int16_half b) {
        return _mm256_max_epi16(a, b);
    }

    inline vec_int16_half setzero_epi16_half() {
        return _mm256_setzero_si256();
    }

    inline vec_int16_half set1_epi16_half(int16_t v) {
        return _mm256_set1_epi16(v);
    }

    inline void store_epi16_half(int16_t* p, vec_int16_half v) {
        _mm256_storeu_si256((__m256i*)p, v);
    }


#endif

#ifdef USE_AVX2
    using vec_int8 = __m256i;
    using vec_uint8 = __m256i;
    using vec_int16 = __m256i;
    using vec_uint16 = __m256i;
    using vec_int32 = __m256i;
    using vec_uint32 = __m256i;

    inline vec_int8 setzero_epi8() {
        return _mm256_setzero_si256();
    }

    inline vec_int16 setzero_epi16() {
        return _mm256_setzero_si256();
    }

    inline vec_int32 setzero_epi32() {
        return _mm256_setzero_si256();
    }

    inline vec_int16 set1_epi16(int i) {
        return _mm256_set1_epi16(i);
    }

    inline vec_int32 set1_epi32(int i) {
        return _mm256_set1_epi32(i);
    }

    inline vec_int8 load_epi8(int8_t* ptr) {
        return _mm256_loadu_si256((const __m256i*)ptr);
    }

    inline vec_int8 load_epi8(uint8_t* ptr) {
        return _mm256_loadu_si256((const __m256i*)ptr);
    }

    inline vec_int16 load_epi16(int16_t* ptr) {
        return _mm256_loadu_si256((const __m256i*)ptr);
    }

    inline vec_int16 load_epi16(uint16_t* ptr) {
        return _mm256_loadu_si256((const __m256i*)ptr);
    }

    inline vec_int32 load_epi32(int32_t* ptr) {
        return _mm256_loadu_si256((const __m256i*)ptr);
    }

    inline void store_epi8(int8_t* ptr, vec_int8 v) {
        _mm256_storeu_si256((__m256i*)ptr, v);
    }

    inline void store_epi8(uint8_t* ptr, vec_int8 v) {
        _mm256_storeu_si256((__m256i*)ptr, v);
    }

    inline void store_epi16(int16_t* ptr, vec_int16 v) {
        _mm256_storeu_si256((__m256i*)ptr, v);
    }

    inline void store_epi32(int32_t* ptr, vec_int32 v) {
        _mm256_storeu_si256((__m256i*)ptr, v);
    }

    inline vec_int8 packs_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm256_packs_epi16(v1, v2);
    }

    inline vec_int16 packs_epi32(vec_int32 v1, vec_int32 v2) {
        return _mm256_packs_epi32(v1, v2);
    }

    inline vec_int8 packus_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm256_packus_epi16(v1, v2);
    }

    inline vec_int16 packus_epi32(vec_int32 v1, vec_int32 v2) {
        return _mm256_packus_epi32(v1, v2);
    }

    inline vec_int8 max_epi8(vec_int8 v1, vec_int8 v2) {
        return _mm256_max_epi8(v1, v2);
    }

    inline vec_int8 min_epi8(vec_int8 v1, vec_int8 v2) {
        return _mm256_min_epi8(v1, v2);
    }

    inline vec_int16 max_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm256_max_epi16(v1, v2);
    }

    inline vec_int16 min_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm256_min_epi16(v1, v2);
    }

    inline vec_int16 add_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm256_add_epi16(v1, v2);
    }

    inline vec_int32 add_epi32(vec_int32 v1, vec_int32 v2) {
        return _mm256_add_epi32(v1, v2);
    }

    inline vec_int16 sub_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm256_sub_epi16(v1, v2);
    }

    inline vec_int32 madd_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm256_madd_epi16(v1, v2);
    }

    inline vec_int16 mullo_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm256_mullo_epi16(v1, v2);
    }

    inline vec_int16 mulhi_epi16(vec_int16 v1, vec_int16 v2) {
        return _mm256_mulhi_epi16(v1, v2);
    }

    inline vec_int16 maddubs_epi16(vec_int8 v1, vec_int8 v2) {
        return _mm256_maddubs_epi16(v1, v2);
    }

    inline vec_int32 slli_epi16(vec_int32 v, int i) {
        #if defined(__aarch64__) || defined(_M_ARM64)
            // SIMDe maps immediate-only NEON shifts to vshlq_n_* helpers,
            // which require a compile-time constant. Bread's wrapper takes
            // a runtime int, so use the variable-count AVX2 equivalent.
            return _mm256_sll_epi16(v, _mm_cvtsi32_si128(i));
        #else
            return _mm256_slli_epi16(v, i);
        #endif
    }

    inline vec_int32 srai_epi32(vec_int32 v, int i) {
        #if defined(__aarch64__) || defined(_M_ARM64)
            return _mm256_sra_epi32(v, _mm_cvtsi32_si128(i));
        #else
            return _mm256_srai_epi32(v, i);
        #endif
    }

    #if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        // The L1 sparse NNUE kernel feeds unsigned activations (pairwise
        // screlu output is 0..126) and signed int8 weights to this operation.
        // This keeps the non-saturating SDOT arithmetic equivalent to the
        // AVX-VNNI byte dot product and the baseline pairwise fallback. A
        // 256-bit SIMDe value consists of two 128-bit NEON halves; each SDOT
        // updates four 32-bit accumulators.
        inline vec_int32 dpbusd_epi32(vec_int32 sum, vec_int8 v1, vec_int8 v2) {
            simde__m256i_private sum_private = simde__m256i_to_private(sum);
            const simde__m256i_private v1_private = simde__m256i_to_private(v1);
            const simde__m256i_private v2_private = simde__m256i_to_private(v2);

            for (int half = 0; half < 2; ++half) {
                simde__m128i_private accum = simde__m128i_to_private(sum_private.m128i[half]);
                const simde__m128i_private input = simde__m128i_to_private(v1_private.m128i[half]);
                const simde__m128i_private weights = simde__m128i_to_private(v2_private.m128i[half]);

                accum.neon_i32 = vdotq_s32(accum.neon_i32, input.neon_u8, weights.neon_i8);
                sum_private.m128i[half] = simde__m128i_from_private(accum);
            }

            return simde__m256i_from_private(sum_private);
        }
    #elif defined(HAS_VNNI256)
        inline vec_int32 dpbusd_epi32(vec_int32 sum, vec_int8 v1, vec_int8 v2) {
            return _mm256_dpbusd_epi32(sum, v1, v2);
        }
    #else
        inline vec_int32 dpbusd_epi32(vec_int32 sum, vec_int8 v1, vec_int8 v2) {
            const vec_int16 prod = maddubs_epi16(v1, v2);
            return add_epi32(sum, madd_epi16(prod, set1_epi16(1)));
        }
    #endif

    inline uint8_t nonzero_mask_epi32(vec_int32 v) {
        uint8_t z_bitmask = _mm256_movemask_ps(
            (__m256)_mm256_cmpeq_epi32(v, _mm256_setzero_si256())
        );
        return ~z_bitmask;
    }

    // defined when USE_AVX2 only:

    template<int mask>
    inline vec_int32 permute4x64_epi64(vec_int32 v) {
        return _mm256_permute4x64_epi64(v, mask);
    }

    template<int mask>
    inline vec_int32 permute2x128_si256(vec_int32 v1, vec_int32 v2) {
        return _mm256_permute2x128_si256(v1, v2, mask);
    }

    inline vec_int32 hadd_epi32(vec_int32 v1, vec_int32 v2) {
        return _mm256_hadd_epi32(v1, v2);
    }

#endif

constexpr int NUM_AVX_REGISTERS = 8;
constexpr int INT32_PER_REG = sizeof(vec_int32) / sizeof(int32_t);
constexpr int INT16_PER_REG = sizeof(vec_int16) / sizeof(int16_t);
constexpr int INT8_PER_REG = sizeof(vec_int8) / sizeof(int8_t);