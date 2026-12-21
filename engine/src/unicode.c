// Code points as llama.cpp's tokenizer sees them.
#include "unicode.h"

uint32_t magma_utf8_next(const uint8_t *s, size_t len, size_t *off) {
    const size_t i = *off;
    const uint8_t c = s[i];
    // Sequence length from the lead byte, and the smallest code point it may encode; a lead
    // of 10xxxxxx or 11111xxx starts nothing.
    uint32_t n, min, cpt;
    if (c < 0x80) {
        *off = i + 1;
        return c;
    } else if ((c & 0xE0) == 0xC0) {
        n = 2, min = 0x80, cpt = c & 0x1F;
    } else if ((c & 0xF0) == 0xE0) {
        n = 3, min = 0x800, cpt = c & 0x0F;
    } else if ((c & 0xF8) == 0xF0) {
        n = 4, min = 0x10000, cpt = c & 0x07;
    } else {
        *off = i + 1;
        return MAGMA_U_REPLACEMENT;
    }
    if (i + n > len) {
        *off = i + 1;
        return MAGMA_U_REPLACEMENT;
    }
    for (uint32_t k = 1; k < n; k++) {
        if ((s[i + k] & 0xC0) != 0x80) {
            *off = i + 1;
            return MAGMA_U_REPLACEMENT;
        }
        cpt = (cpt << 6) | (s[i + k] & 0x3F);
    }
    if (cpt < min || cpt > 0x10FFFF) {
        *off = i + 1;
        return MAGMA_U_REPLACEMENT;
    }
    *off = i + n;
    return cpt;
}

int magma_utf8_put(uint32_t cpt, uint8_t *out) {
    if (cpt < 0x80) {
        out[0] = (uint8_t)cpt;
        return 1;
    }
    if (cpt < 0x800) {
        out[0] = (uint8_t)(0xC0 | (cpt >> 6));
        out[1] = (uint8_t)(0x80 | (cpt & 0x3F));
        return 2;
    }
    if (cpt < 0x10000) {
        out[0] = (uint8_t)(0xE0 | (cpt >> 12));
        out[1] = (uint8_t)(0x80 | ((cpt >> 6) & 0x3F));
        out[2] = (uint8_t)(0x80 | (cpt & 0x3F));
        return 3;
    }
    out[0] = (uint8_t)(0xF0 | (cpt >> 18));
    out[1] = (uint8_t)(0x80 | ((cpt >> 12) & 0x3F));
    out[2] = (uint8_t)(0x80 | ((cpt >> 6) & 0x3F));
    out[3] = (uint8_t)(0x80 | (cpt & 0x3F));
    return 4;
}

uint16_t magma_unicode_flags(uint32_t cpt) {
    if (cpt >= magma_ucd_ranges[magma_ucd_n_ranges - 1].start) return MAGMA_U_UNDEFINED;
    // The last range whose start is at or below cpt.
    uint32_t lo = 0, hi = magma_ucd_n_ranges - 1;
    while (hi - lo > 1) {
        const uint32_t mid = lo + (hi - lo) / 2;
        if (magma_ucd_ranges[mid].start <= cpt) lo = mid;
        else hi = mid;
    }
    uint16_t f = magma_ucd_ranges[lo].flags;
    uint32_t a = 0, b = magma_ucd_n_space;
    while (a < b) {
        const uint32_t mid = a + (b - a) / 2;
        if (magma_ucd_space[mid] < cpt) a = mid + 1;
        else b = mid;
    }
    if (a < magma_ucd_n_space && magma_ucd_space[a] == cpt) f |= MAGMA_U_WHITESPACE;
    return f;
}

uint32_t magma_unicode_lower_ascii(uint32_t cpt) {
    uint32_t a = 0, b = magma_ucd_n_lower_ascii;
    while (a < b) {
        const uint32_t mid = a + (b - a) / 2;
        if (magma_ucd_lower_ascii[mid][0] < cpt) a = mid + 1;
        else b = mid;
    }
    return a < magma_ucd_n_lower_ascii && magma_ucd_lower_ascii[a][0] == cpt ? magma_ucd_lower_ascii[a][1] : cpt;
}
