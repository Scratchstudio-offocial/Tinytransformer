/*!
 * tinytransformer  v2.0.0
 * A complete transformer in one JavaScript file. No dependencies.
 *
 * RoPE · RMSNorm · SwiGLU · GQA · tied embeddings · z-loss · soft-cap
 * Analytic backprop · AdamW · ternary QAT · KV-cache · speculative decoding
 * Self-auditing: call checkGradients() to verify backprop numerically.
 *
 * MIT License · Copyright (c) 2026 Arsad · Scratch Studio
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 */
(function (root, factory) {
  const T = factory();
  if (typeof module === 'object' && module.exports) module.exports = T;
  if (root) root.TinyTransformer = T;
})(typeof self !== 'undefined' ? self : this, function () {
'use strict';

/* ══════════════════════════════════════════════════════════════
   TABLE MATH — precomputed, linearly interpolated.
   Not faster than native Math.*; it is DETERMINISTIC across devices.
   Lineage: Mind-cell.f.py SIGMOID_TABLE / fast_sigmoid().
   ══════════════════════════════════════════════════════════════ */
const TableMath = (function () {
  function build(f, lo, hi, n) {
    const t = new Float32Array(n + 1), step = (hi - lo) / n;
    for (let i = 0; i <= n; i++) t[i] = f(lo + i * step);
    return { t, lo, hi, step, n };
  }
  function look(T, x) {
    if (x <= T.lo) return T.t[0];
    if (x >= T.hi) return T.t[T.n];
    const p = (x - T.lo) / T.step, i = p | 0, f = p - i;
    return T.t[i] + (T.t[i + 1] - T.t[i]) * f;
  }
  const sig = x => 1 / (1 + Math.exp(-x));
  const SIG = build(sig, -24, 24, 16384);
  const EXP = build(Math.exp, -24, 0, 16384);

  /* rsqrt MUST be log-spaced: linear spacing gives ~3x error near zero */
  const RN = 8192, RLO = Math.log(1e-8), RHI = Math.log(1e4), RS = (RHI - RLO) / RN;
  const RSQ = new Float32Array(RN + 1);
  for (let i = 0; i <= RN; i++) RSQ[i] = 1 / Math.sqrt(Math.exp(RLO + i * RS));

  const api = {
    sigmoid: x => look(SIG, x),
    exp: x => (x <= -24 ? 0 : x >= 0 ? 1 : look(EXP, x)),
    rsqrt(v) {
      if (v <= 1e-8) return RSQ[0];
      if (v >= 1e4) return RSQ[RN];
      const p = (Math.log(v) - RLO) / RS, i = p | 0, f = p - i;
      return RSQ[i] + (RSQ[i + 1] - RSQ[i]) * f;
    },
    silu: x => x * look(SIG, x),
    /* d/dx [x·σ(x)] = σ(x)·(1 + x·(1 − σ(x))) */
    dsilu(x) { const s = look(SIG, x); return s * (1 + x * (1 - s)); },
    softmax(x) {
      let m = -Infinity;
      for (let i = 0; i < x.length; i++) if (x[i] > m) m = x[i];
      let s = 0;
      for (let i = 0; i < x.length; i++) { x[i] = api.exp(x[i] - m); s += x[i]; }
      const inv = 1 / s;
      for (let i = 0; i < x.length; i++) x[i] *= inv;
      return x;
    },
    bytes: () => (SIG.n + 1 + EXP.n + 1 + RN + 1) * 4
  };
  return api;
})();

/* ══════════════════════════════════════════════════════════════
   TOKENIZERS — byte-level is lossless for every script on Earth.
   ══════════════════════════════════════════════════════════════ */
const _enc = new TextEncoder(), _dec = new TextDecoder();

class ByteTokenizer {
  constructor() { this.vocabSize = 256; this.kind = 'byte'; }
  encode(s) { return Array.from(_enc.encode(String(s))); }
  decode(a) { return _dec.decode(new Uint8Array(a)); }
  save() { return { kind: 'byte' }; }
  static load() { return new ByteTokenizer(); }
}

class BPETokenizer {
  constructor(vocabSize) {
    this.vocabSize = vocabSize || 512; this.kind = 'bpe';
    this.merges = []; this.vocab = new Map();
    for (let i = 0; i < 256; i++) this.vocab.set(i, [i]);
  }
  train(text, maxMerges) {
    const target = Math.min(this.vocabSize, 256 + (maxMerges || this.vocabSize - 256));
    let seqs = [Array.from(_enc.encode(text))];
    while (this.vocab.size < target) {
      const cnt = new Map();
      for (const s of seqs)
        for (let i = 0; i + 1 < s.length; i++) {
          const k = s[i] * 65536 + s[i + 1];
          cnt.set(k, (cnt.get(k) || 0) + 1);
        }
      let best = -1, bn = 1;
      for (const [k, n] of cnt) if (n > bn) { bn = n; best = k; }
      if (best < 0) break;
      const a = (best / 65536) | 0, b = best % 65536, id = this.vocab.size;
      this.vocab.set(id, this.vocab.get(a).concat(this.vocab.get(b)));
      this.merges.push([a, b]);
      seqs = seqs.map(s => {
        const o = []; let i = 0;
        while (i < s.length) {
          if (i + 1 < s.length && s[i] === a && s[i + 1] === b) { o.push(id); i += 2; }
          else o.push(s[i++]);
        }
        return o;
      });
    }
    return this;
  }
  encode(s) {
    let a = Array.from(_enc.encode(String(s)));
    for (let m = 0; m < this.merges.length; m++) {
      const [x, y] = this.merges[m], id = 256 + m, o = [];
      let i = 0;
      while (i < a.length) {
        if (i + 1 < a.length && a[i] === x && a[i + 1] === y) { o.push(id); i += 2; }
        else o.push(a[i++]);
      }
      a = o;
    }
    return a;
  }
  decode(ids) {
    const b = [];
    for (const id of ids) { const v = this.vocab.get(id); if (v) for (const x of v) b.push(x); }
    return _dec.decode(new Uint8Array(b));
  }
  save() { return { kind: 'bpe', vocabSize: this.vocabSize, merges: this.merges }; }
  static load(o) {
    const t = new BPETokenizer(o.vocabSize);
    t.merges = o.merges || [];
    for (let m = 0; m < t.merges.length; m++) {
      const [a, b] = t.merges[m];
      t.vocab.set(256 + m, t.vocab.get(a).concat(t.vocab.get(b)));
    }
    return t;
  }
}

/* ══════════════════════════════════════════════════════════════
   PRESETS
   ══════════════════════════════════════════════════════════════ */
const presets = {
  nano:   { V: 64,   L: 2, D: 32,  H: 4, KVH: 4, CTX: 32  },
  micro:  { V: 128,  L: 2, D: 64,  H: 4, KVH: 4, CTX: 64  },
  tiny:   { V: 256,  L: 2, D: 64,  H: 4, KVH: 2, CTX: 64  },
  small:  { V: 256,  L: 4, D: 128, H: 4, KVH: 2, CTX: 128 },
  base:   { V: 512,  L: 4, D: 128, H: 4, KVH: 2, CTX: 128 },
  char2k: { V: 2048, L: 4, D: 128, H: 8, KVH: 2, CTX: 128 }
};

/* ══════════════════════════════════════════════════════════════
   THE TRANSFORMER
   ══════════════════════════════════════════════════════════════ */
class TinyTransformer {
  constructor(cfg, tokenizer) {
    const c = Object.assign(
      { V: 256, L: 2, D: 64, H: 4, KVH: 2, CTX: 64, mult: 8 / 3,
        ropeBase: 10000, zLoss: 0, softCap: 0, ternary: false }, cfg);
    if (c.D % c.H) throw new Error('D must be divisible by H');
    if (c.H % c.KVH) throw new Error('H must be divisible by KVH');
    this.cfg = c;
    this.HD = c.D / c.H;
    if (this.HD % 2) throw new Error('head dim must be even for RoPE');
    this.KV = c.KVH * this.HD;
    this.group = c.H / c.KVH;
    this.F = Math.max(16, Math.ceil(c.D * c.mult / 16) * 16);
    this.tok = tokenizer || new ByteTokenizer();
    if (this.tok.vocabSize > c.V) throw new Error('tokenizer vocab exceeds model V');

    this._layout();
    this.P = new Float32Array(this.nParams);   // master weights
    this.G = new Float32Array(this.nParams);   // gradients
    this.M = new Float32Array(this.nParams);   // Adam 1st moment
    this.Vm = new Float32Array(this.nParams);  // Adam 2nd moment
    this.Q = this.P;                           // effective weights (aliased unless ternary)
    this._init();
    this._ropeTables();
    this._scratch();
    this.step = 0;
    if (c.ternary) this.enableTernary(true);
  }

  /* ---------- layout: one flat array, named offsets ---------- */
  _layout() {
    const { V, L, D, CTX } = this.cfg, F = this.F, KV = this.KV;
    let o = 0; const O = { layers: [] }, tensors = [];
    const take = (n, name, kind) => {
      const s = o; o += n;
      tensors.push({ name, off: s, len: n, kind });
      return s;
    };
    O.wte = take(V * D, 'wte', 'emb');
    for (let l = 0; l < L; l++) {
      O.layers.push({
        rms1: take(D, `l${l}.rms1`, 'norm'),
        wq: take(D * D,  `l${l}.wq`, 'body'),
        wk: take(D * KV, `l${l}.wk`, 'body'),
        wv: take(D * KV, `l${l}.wv`, 'body'),
        wo: take(D * D,  `l${l}.wo`, 'body'),
        rms2: take(D, `l${l}.rms2`, 'norm'),
        w1: take(D * F, `l${l}.w1`, 'body'),
        w3: take(D * F, `l${l}.w3`, 'body'),
        w2: take(F * D, `l${l}.w2`, 'body')
      });
    }
    O.rmsf = take(D, 'rmsf', 'norm');
    this.O = O; this.nParams = o; this.tensors = tensors;

    /* decoupled weight decay applies to matrices only, never norms/embeddings */
    this.decay = new Uint8Array(o);
    for (const t of tensors) if (t.kind === 'body') this.decay.fill(1, t.off, t.off + t.len);
  }

  _init() {
    const { D, L, V, CTX } = this.cfg, P = this.P, O = this.O;
    const fill = (off, n, s) => { for (let i = 0; i < n; i++) P[off + i] = gauss() * s; };
    fill(O.wte, V * D, 0.02);
    for (let l = 0; l < L; l++) {
      const b = O.layers[l];
      for (let i = 0; i < D; i++) { P[b.rms1 + i] = 1; P[b.rms2 + i] = 1; }
      const s = Math.sqrt(2 / (D * 2));
      fill(b.wq, D * D, s); fill(b.wk, D * this.KV, s);
      fill(b.wv, D * this.KV, s); fill(b.wo, D * D, s);
      fill(b.w1, D * this.F, Math.sqrt(2 / D));
      fill(b.w3, D * this.F, Math.sqrt(2 / D));
      fill(b.w2, this.F * D, Math.sqrt(2 / this.F));
    }
    for (let i = 0; i < D; i++) P[O.rmsf + i] = 1;
  }

  /* ---------- RoPE: cos/sin per (position, pair) ---------- */
  _ropeTables() {
    const half = this.HD / 2, CTX = this.cfg.CTX, base = this.cfg.ropeBase;
    this.rc = new Float32Array(CTX * half);
    this.rs = new Float32Array(CTX * half);
    for (let p = 0; p < CTX; p++)
      for (let i = 0; i < half; i++) {
        const th = p * Math.pow(base, -2 * i / this.HD);
        this.rc[p * half + i] = Math.cos(th);
        this.rs[p * half + i] = Math.sin(th);
      }
  }
  /* in-place rotation of one head slice */
  _rope(v, off, pos) {
    const half = this.HD / 2, b = pos * half;
    for (let i = 0; i < half; i++) {
      const c = this.rc[b + i], s = this.rs[b + i];
      const x0 = v[off + 2 * i], x1 = v[off + 2 * i + 1];
      v[off + 2 * i]     = x0 * c - x1 * s;
      v[off + 2 * i + 1] = x0 * s + x1 * c;
    }
  }
  /* rotation is orthogonal → gradient uses the transpose (−angle) */
  _ropeT(v, off, pos) {
    const half = this.HD / 2, b = pos * half;
    for (let i = 0; i < half; i++) {
      const c = this.rc[b + i], s = this.rs[b + i];
      const g0 = v[off + 2 * i], g1 = v[off + 2 * i + 1];
      v[off + 2 * i]     =  g0 * c + g1 * s;
      v[off + 2 * i + 1] = -g0 * s + g1 * c;
    }
  }

  /* ---------- scratch buffers, allocated once ---------- */
  _scratch() {
    const { CTX: T, D, V, L, H } = this.cfg, F = this.F, KV = this.KV;
    const f = n => new Float32Array(n);
    this.S = {
      x: f(T * D), logits: f(T * V), dLogits: f(T * V),
      nf: f(T * D), zf: f(T * D), ivf: f(T),
      dx: f(T * D), dq: f(T * D), dk: f(T * KV), dv: f(T * KV),
      dao: f(T * D), dn: f(T * D), dg: f(T * F), du: f(T * F), dh: f(T * F),
      tmp: f(Math.max(D, F, KV)), tmp2: f(Math.max(D, F, KV)),
      sc: f(T), dp: f(T),
      probs: f(L * H * T * T),        // memory: L·H·T² floats
      cache: []
    };
    for (let l = 0; l < L; l++) this.S.cache.push({
      n1: f(T * D), z1: f(T * D), iv1: f(T),
      q: f(T * D), k: f(T * KV), v: f(T * KV), ao: f(T * D),
      n2: f(T * D), z2: f(T * D), iv2: f(T),
      g: f(T * F), u: f(T * F), h: f(T * F),
      pOff: l * H * T * T
    });
  }

  /* ---------- ternary QAT (BitNet b1.58 style) ---------- */
  enableTernary(on) {
    this.cfg.ternary = !!on;
    if (on) {
      if (this.Q === this.P) this.Q = new Float32Array(this.nParams);
      this.quantize();
    } else this.Q = this.P;
    return this;
  }
  /* absmean scale per tensor; STE passes gradient straight to master */
  quantize() {
    if (!this.cfg.ternary) return;
    const P = this.P, Q = this.Q;
    for (const t of this.tensors) {
      if (t.kind !== 'body') {
        for (let i = 0; i < t.len; i++) Q[t.off + i] = P[t.off + i];
        continue;
      }
      let sum = 0;
      for (let i = 0; i < t.len; i++) sum += Math.abs(P[t.off + i]);
      const a = (sum / t.len) || 1e-8;
      t.alpha = a;
      for (let i = 0; i < t.len; i++) {
        const r = Math.round(P[t.off + i] / a);
        Q[t.off + i] = a * (r > 1 ? 1 : r < -1 ? -1 : r);
      }
    }
  }

  /* ---------- primitives ---------- */
  _mm(src, sOff, wOff, ni, no, dst, dOff) {
    const Q = this.Q;
    for (let o = 0; o < no; o++) {
      let s = 0;
      for (let i = 0; i < ni; i++) s += src[sOff + i] * Q[wOff + i * no + o];
      dst[dOff + o] = s;
    }
  }
  /* RMSNorm: z = x·rsqrt(mean(x²)+ε);  y = z·g   (no mean, no bias) */
  _rms(src, sOff, gOff, dst, dOff, z, zOff, iv, t) {
    const D = this.cfg.D, Q = this.Q;
    let ss = 0;
    for (let i = 0; i < D; i++) { const v = src[sOff + i]; ss += v * v; }
    const inv = TableMath.rsqrt(ss / D + 1e-6);
    iv[t] = inv;
    for (let i = 0; i < D; i++) {
      const zz = src[sOff + i] * inv;
      z[zOff + i] = zz;
      dst[dOff + i] = zz * Q[gOff + i];
    }
  }
  /* derives to: dx_i = inv·(dz_i − z_i·mean(dz·z)) + dx_i
     where dz_i = dy_i·g_i,  gG_i += dy_i·z_i               */
  _rmsBack(dy, z, zOff, iv, gOff, t) {
    const D = this.cfg.D, Q = this.Q, G = this.G, S = this.S;
    let m = 0;
    for (let i = 0; i < D; i++) {
      const zz = z[zOff + i], dz = dy[i] * Q[gOff + i];
      S.tmp2[i] = dz;
      G[gOff + i] += dy[i] * zz;
      m += dz * zz;
    }
    m /= D;
    for (let i = 0; i < D; i++)
      S.dx[t * D + i] += iv * (S.tmp2[i] - z[zOff + i] * m);
  }

  /* ---------- FORWARD (parallel, causal) ---------- */
  forward(ids, keep) {
    const { D, H, KVH, V, L, CTX, softCap } = this.cfg, F = this.F, HD = this.HD, KV = this.KV;
    const T = ids.length, Q = this.Q, O = this.O, S = this.S;
    const inv = 1 / Math.sqrt(HD), grp = this.group;

    for (let t = 0; t < T; t++)
      for (let d = 0; d < D; d++) S.x[t * D + d] = Q[O.wte + ids[t] * D + d];

    for (let l = 0; l < L; l++) {
      const b = O.layers[l], C = S.cache[l];
      for (let t = 0; t < T; t++)
        this._rms(S.x, t * D, b.rms1, C.n1, t * D, C.z1, t * D, C.iv1, t);
      for (let t = 0; t < T; t++) {
        this._mm(C.n1, t * D, b.wq, D, D,  C.q, t * D);
        this._mm(C.n1, t * D, b.wk, D, KV, C.k, t * KV);
        this._mm(C.n1, t * D, b.wv, D, KV, C.v, t * KV);
        for (let h = 0; h < H;   h++) this._rope(C.q, t * D  + h * HD, t);
        for (let h = 0; h < KVH; h++) this._rope(C.k, t * KV + h * HD, t);
      }

      C.ao.fill(0, 0, T * D);
      for (let h = 0; h < H; h++) {
        const qo = h * HD, ko = ((h / grp) | 0) * HD, pB = C.pOff + h * T * T;
        for (let t = 0; t < T; t++) {
          let mx = -Infinity;
          for (let s = 0; s <= t; s++) {
            let dot = 0;
            for (let d = 0; d < HD; d++) dot += C.q[t * D + qo + d] * C.k[s * KV + ko + d];
            const v = dot * inv; S.sc[s] = v; if (v > mx) mx = v;
          }
          let Z = 0;
          for (let s = 0; s <= t; s++) { const e = TableMath.exp(S.sc[s] - mx); S.sc[s] = e; Z += e; }
          const iZ = 1 / Z;
          for (let s = 0; s <= t; s++) {
            const p = S.sc[s] * iZ;
            if (keep) S.probs[pB + t * T + s] = p;
            for (let d = 0; d < HD; d++) C.ao[t * D + qo + d] += p * C.v[s * KV + ko + d];
          }
        }
      }

      for (let t = 0; t < T; t++) {
        this._mm(C.ao, t * D, b.wo, D, D, S.tmp, 0);
        for (let d = 0; d < D; d++) S.x[t * D + d] += S.tmp[d];
      }
      for (let t = 0; t < T; t++) {
        this._rms(S.x, t * D, b.rms2, C.n2, t * D, C.z2, t * D, C.iv2, t);
        this._mm(C.n2, t * D, b.w1, D, F, C.g, t * F);
        this._mm(C.n2, t * D, b.w3, D, F, C.u, t * F);
        for (let j = 0; j < F; j++) C.h[t * F + j] = TableMath.silu(C.g[t * F + j]) * C.u[t * F + j];
        this._mm(C.h, t * F, b.w2, F, D, S.tmp, 0);
        for (let d = 0; d < D; d++) S.x[t * D + d] += S.tmp[d];
      }
    }

    for (let t = 0; t < T; t++) {
      this._rms(S.x, t * D, O.rmsf, S.nf, t * D, S.zf, t * D, S.ivf, t);
      for (let c = 0; c < V; c++) {
        let s = 0; const w = O.wte + c * D;
        for (let d = 0; d < D; d++) s += S.nf[t * D + d] * Q[w + d];
        S.logits[t * V + c] = softCap ? softCap * Math.tanh(s / softCap) : s;
      }
    }
    return S.logits;
  }

  /* ---------- LOSS + ANALYTIC BACKWARD ---------- */
  lossAndGrad(ids, targets, scale) {
    const { D, H, KVH, V, L, zLoss, softCap } = this.cfg, F = this.F, HD = this.HD, KV = this.KV;
    const T = ids.length, Q = this.Q, G = this.G, O = this.O, S = this.S;
    const inv = 1 / Math.sqrt(HD), grp = this.group;
    const sc = scale === undefined ? 1 / T : scale;

    const lg = this.forward(ids, true);
    let loss = 0;
    for (let t = 0; t < T; t++) {
      const o = t * V;
      let mx = -Infinity;
      for (let c = 0; c < V; c++) if (lg[o + c] > mx) mx = lg[o + c];
      let Z = 0;
      for (let c = 0; c < V; c++) Z += TableMath.exp(lg[o + c] - mx);
      const logZ = Math.log(Z);
      loss += -(lg[o + targets[t]] - mx - logZ);
      if (zLoss) loss += zLoss * logZ * logZ;
      for (let c = 0; c < V; c++) {
        const p = TableMath.exp(lg[o + c] - mx) / Z;
        let g = (p - (c === targets[t] ? 1 : 0));
        if (zLoss) g += 2 * zLoss * logZ * p;
        if (softCap) { const th = lg[o + c] / softCap; g *= (1 - th * th); }
        S.dLogits[o + c] = g * sc;
      }
    }

    S.dx.fill(0, 0, T * D);
    /* tied head + final RMSNorm */
    for (let t = 0; t < T; t++) {
      S.dn.fill(0, 0, D);
      for (let c = 0; c < V; c++) {
        const g = S.dLogits[t * V + c], w = O.wte + c * D;
        for (let d = 0; d < D; d++) {
          S.dn[d] += g * Q[w + d];
          G[w + d] += g * S.zf[t * D + d] * Q[O.rmsf + d];
        }
      }
      this._rmsBack(S.dn, S.zf, t * D, S.ivf[t], O.rmsf, t);
    }

    for (let l = L - 1; l >= 0; l--) {
      const b = O.layers[l], C = S.cache[l];

      /* SwiGLU backward:  h = silu(g)·u
         dh = dx·w2ᵀ ; dg = dh·u·silu'(g) ; du = dh·silu(g) */
      for (let t = 0; t < T; t++) {
        S.dh.fill(0, 0, F);
        for (let j = 0; j < F; j++) {
          let s = 0; const w = b.w2 + j * D;
          for (let d = 0; d < D; d++) {
            G[w + d] += C.h[t * F + j] * S.dx[t * D + d];
            s += Q[w + d] * S.dx[t * D + d];
          }
          S.dh[j] = s;
        }
        for (let j = 0; j < F; j++) {
          const gv = C.g[t * F + j], uv = C.u[t * F + j], dh = S.dh[j];
          S.dg[t * F + j] = dh * uv * TableMath.dsilu(gv);
          S.du[t * F + j] = dh * TableMath.silu(gv);
        }
        S.dn.fill(0, 0, D);
        for (let i = 0; i < D; i++) {
          let s = 0; const w1 = b.w1 + i * F, w3 = b.w3 + i * F;
          for (let j = 0; j < F; j++) {
            G[w1 + j] += C.n2[t * D + i] * S.dg[t * F + j];
            G[w3 + j] += C.n2[t * D + i] * S.du[t * F + j];
            s += Q[w1 + j] * S.dg[t * F + j] + Q[w3 + j] * S.du[t * F + j];
          }
          S.dn[i] = s;
        }
        this._rmsBack(S.dn, C.z2, t * D, C.iv2[t], b.rms2, t);
      }

      /* attention backward (GQA: kv grads accumulate across the query group) */
      S.dao.fill(0, 0, T * D);
      for (let t = 0; t < T; t++)
        for (let i = 0; i < D; i++) {
          let s = 0;
          for (let d = 0; d < D; d++) {
            G[b.wo + i * D + d] += C.ao[t * D + i] * S.dx[t * D + d];
            s += Q[b.wo + i * D + d] * S.dx[t * D + d];
          }
          S.dao[t * D + i] = s;
        }

      S.dq.fill(0, 0, T * D); S.dk.fill(0, 0, T * KV); S.dv.fill(0, 0, T * KV);
      for (let h = 0; h < H; h++) {
        const qo = h * HD, ko = ((h / grp) | 0) * HD, pB = C.pOff + h * T * T;
        for (let t = 0; t < T; t++) {
          let dot = 0;
          for (let s = 0; s <= t; s++) {
            const p = S.probs[pB + t * T + s];
            let a = 0;
            for (let d = 0; d < HD; d++) {
              S.dv[s * KV + ko + d] += p * S.dao[t * D + qo + d];
              a += C.v[s * KV + ko + d] * S.dao[t * D + qo + d];
            }
            S.dp[s] = a; dot += a * p;
          }
          for (let s = 0; s <= t; s++) {
            const p = S.probs[pB + t * T + s];
            const ds = p * (S.dp[s] - dot) * inv;
            for (let d = 0; d < HD; d++) {
              S.dq[t * D  + qo + d] += ds * C.k[s * KV + ko + d];
              S.dk[s * KV + ko + d] += ds * C.q[t * D  + qo + d];
            }
          }
        }
      }
      /* undo RoPE on the gradients before projecting back */
      for (let t = 0; t < T; t++) {
        for (let h = 0; h < H;   h++) this._ropeT(S.dq, t * D  + h * HD, t);
        for (let h = 0; h < KVH; h++) this._ropeT(S.dk, t * KV + h * HD, t);
      }

      for (let t = 0; t < T; t++) {
        S.dn.fill(0, 0, D);
        for (let i = 0; i < D; i++) {
          let s = 0;
          for (let d = 0; d < D; d++) {
            G[b.wq + i * D + d] += C.n1[t * D + i] * S.dq[t * D + d];
            s += Q[b.wq + i * D + d] * S.dq[t * D + d];
          }
          for (let d = 0; d < KV; d++) {
            G[b.wk + i * KV + d] += C.n1[t * D + i] * S.dk[t * KV + d];
            G[b.wv + i * KV + d] += C.n1[t * D + i] * S.dv[t * KV + d];
            s += Q[b.wk + i * KV + d] * S.dk[t * KV + d]
               + Q[b.wv + i * KV + d] * S.dv[t * KV + d];
          }
          S.dn[i] = s;
        }
        this._rmsBack(S.dn, C.z1, t * D, C.iv1[t], b.rms1, t);
      }
    }

    for (let t = 0; t < T; t++)
      for (let d = 0; d < D; d++) G[O.wte + ids[t] * D + d] += S.dx[t * D + d];

    return loss / T;
  }

  /* ---------- optimisation ---------- */
  zeroGrad() { this.G.fill(0); }

  applyGrad(lr, clip, wd) {
    const P = this.P, G = this.G, M = this.M, Vm = this.Vm, dec = this.decay, n = this.nParams;
    let sq = 0;
    for (let i = 0; i < n; i++) sq += G[i] * G[i];
    const norm = Math.sqrt(sq);
    const s = (clip && norm > clip) ? clip / (norm + 1e-6) : 1;
    this.step++;
    const b1 = 0.9, b2 = 0.95, eps = 1e-8;
    const c1 = 1 - Math.pow(b1, this.step), c2 = 1 - Math.pow(b2, this.step);
    const w = wd || 0;
    for (let i = 0; i < n; i++) {
      const g = G[i] * s;
      M[i] = b1 * M[i] + (1 - b1) * g;
      Vm[i] = b2 * Vm[i] + (1 - b2) * g * g;
      const upd = (M[i] / c1) / (Math.sqrt(Vm[i] / c2) + eps);
      P[i] -= lr * (upd + (dec[i] ? w * P[i] : 0));   // decoupled decay
    }
    if (this.cfg.ternary) this.quantize();
    return norm;
  }

  trainStep(ids, targets, lr, clip, wd) {
    if (this.cfg.ternary) this.quantize();
    this.zeroGrad();
    const loss = this.lossAndGrad(ids, targets, 1 / ids.length);
    this.applyGrad(lr === undefined ? 0.01 : lr, clip === undefined ? 1 : clip, wd);
    return loss;
  }

  async fit(text, opts) {
    const o = Object.assign({
      steps: 300, lr: 0.01, minLr: 0.0005, batch: 1, seq: 0, clip: 1,
      wd: 0.01, warmup: 20, schedule: 'cosine', onStep: null, yieldMs: 24
    }, opts);
    const T = o.seq || this.cfg.CTX;
    const data = this.tok.encode(text);
    if (data.length < T + 2) throw new Error(`need ≥ ${T + 2} tokens, got ${data.length}`);
    let last = 0; const t0 = now(); let ly = t0;
    for (let s = 1; s <= o.steps; s++) {
      let lr;
      if (s <= o.warmup) lr = o.lr * s / o.warmup;
      else {
        const p = (s - o.warmup) / Math.max(1, o.steps - o.warmup);
        lr = o.schedule === 'wsd'
          ? (p < 0.8 ? o.lr : o.lr * (1 - (p - 0.8) / 0.2) + o.minLr * ((p - 0.8) / 0.2))
          : o.minLr + (o.lr - o.minLr) * 0.5 * (1 + Math.cos(Math.PI * p));
      }
      if (this.cfg.ternary) this.quantize();
      this.zeroGrad();
      let bl = 0;
      for (let b = 0; b < o.batch; b++) {
        const st = (Math.random() * (data.length - T - 1)) | 0;
        bl += this.lossAndGrad(data.slice(st, st + T), data.slice(st + 1, st + T + 1), 1 / (T * o.batch));
      }
      last = bl / o.batch;
      const gn = this.applyGrad(lr, o.clip, o.wd);
      if (o.onStep) o.onStep({ step: s, loss: last, lr, gradNorm: gn, chance: Math.log(this.cfg.V) });
      if (now() - ly > o.yieldMs) { await sleep(0); ly = now(); }
    }
    return { loss: last, steps: o.steps, seconds: (now() - t0) / 1000 };
  }

  /* ---------- KV-cache inference ---------- */
  newCache() {
    const { L, CTX, D, V } = this.cfg, KV = this.KV, f = n => new Float32Array(n);
    const c = { k: [], v: [], len: 0 };
    for (let l = 0; l < L; l++) { c.k.push(f(CTX * KV)); c.v.push(f(CTX * KV)); }
    c.x = f(D); c.n = f(D); c.z = f(D); c.iv = f(1);
    c.q = f(D); c.kk = f(KV); c.vv = f(KV); c.ao = f(D);
    c.g = f(this.F); c.u = f(this.F); c.h = f(this.F);
    c.tmp = f(Math.max(D, this.F)); c.sc = f(CTX); c.logits = f(V);
    return c;
  }

  stepCached(id, pos, c) {
    const { D, H, KVH, V, L, softCap } = this.cfg, F = this.F, HD = this.HD, KV = this.KV;
    const Q = this.Q, O = this.O, x = c.x, inv = 1 / Math.sqrt(HD), grp = this.group;
    for (let d = 0; d < D; d++) x[d] = Q[O.wte + id * D + d];
    for (let l = 0; l < L; l++) {
      const b = O.layers[l];
      this._rms(x, 0, b.rms1, c.n, 0, c.z, 0, c.iv, 0);
      this._mm(c.n, 0, b.wq, D, D,  c.q, 0);
      this._mm(c.n, 0, b.wk, D, KV, c.kk, 0);
      this._mm(c.n, 0, b.wv, D, KV, c.vv, 0);
      for (let h = 0; h < H;   h++) this._rope(c.q,  h * HD, pos);
      for (let h = 0; h < KVH; h++) this._rope(c.kk, h * HD, pos);
      c.k[l].set(c.kk, pos * KV); c.v[l].set(c.vv, pos * KV);
      const K = c.k[l], Vv = c.v[l];
      c.ao.fill(0);
      for (let h = 0; h < H; h++) {
        const qo = h * HD, ko = ((h / grp) | 0) * HD;
        let mx = -Infinity;
        for (let s = 0; s <= pos; s++) {
          let dot = 0;
          for (let d = 0; d < HD; d++) dot += c.q[qo + d] * K[s * KV + ko + d];
          const v = dot * inv; c.sc[s] = v; if (v > mx) mx = v;
        }
        let Z = 0;
        for (let s = 0; s <= pos; s++) { const e = TableMath.exp(c.sc[s] - mx); c.sc[s] = e; Z += e; }
        const iZ = 1 / Z;
        for (let s = 0; s <= pos; s++) {
          const p = c.sc[s] * iZ;
          for (let d = 0; d < HD; d++) c.ao[qo + d] += p * Vv[s * KV + ko + d];
        }
      }
      this._mm(c.ao, 0, b.wo, D, D, c.tmp, 0);
      for (let d = 0; d < D; d++) x[d] += c.tmp[d];
      this._rms(x, 0, b.rms2, c.n, 0, c.z, 0, c.iv, 0);
      this._mm(c.n, 0, b.w1, D, F, c.g, 0);
      this._mm(c.n, 0, b.w3, D, F, c.u, 0);
      for (let j = 0; j < F; j++) c.h[j] = TableMath.silu(c.g[j]) * c.u[j];
      this._mm(c.h, 0, b.w2, F, D, c.tmp, 0);
      for (let d = 0; d < D; d++) x[d] += c.tmp[d];
    }
    this._rms(x, 0, O.rmsf, c.n, 0, c.z, 0, c.iv, 0);
    for (let v = 0; v < V; v++) {
      let s = 0; const w = O.wte + v * D;
      for (let d = 0; d < D; d++) s += c.n[d] * Q[w + d];
      c.logits[v] = softCap ? softCap * Math.tanh(s / softCap) : s;
    }
    c.len = pos + 1;
    return c.logits;
  }

  /* ---------- sampling ---------- */
  static pick(logits, o) {
    const n = logits.length;
    if (!o || o.temp === 0) { let b = 0; for (let i = 1; i < n; i++) if (logits[i] > logits[b]) b = i; return b; }
    const temp = o.temp || 1;
    let idx = []; for (let i = 0; i < n; i++) idx.push(i);
    if (o.topk && o.topk < n) { idx.sort((a, b) => logits[b] - logits[a]); idx = idx.slice(0, o.topk); }
    let mx = -Infinity;
    for (const i of idx) { const v = logits[i] / temp; if (v > mx) mx = v; }
    let Z = 0; const ex = new Map();
    for (const i of idx) { const e = TableMath.exp(logits[i] / temp - mx); ex.set(i, e); Z += e; }
    let order = idx.map(i => [i, ex.get(i) / Z]);
    if (o.topp) {
      order.sort((a, b) => b[1] - a[1]);
      let acc = 0; const keep = [];
      for (const [i, p] of order) { acc += p; keep.push([i, p]); if (acc >= o.topp) break; }
      let Z2 = 0; for (const [, p] of keep) Z2 += p;
      order = keep.map(([i, p]) => [i, p / Z2]);
    }
    let r = Math.random(), a = 0;
    for (const [i, p] of order) { a += p; if (r <= a) return i; }
    return order[order.length - 1][0];
  }

  probsFrom(logits, temp) {
    const p = new Float32Array(logits.length);
    const t = temp || 1;
    for (let i = 0; i < p.length; i++) p[i] = logits[i] / t;
    return TableMath.softmax(p);
  }

  generate(prompt, opts) {
    const o = Object.assign({ tokens: 60, temp: 0.8, topk: 0, topp: 0, stop: null }, opts);
    let ids = typeof prompt === 'string' ? this.tok.encode(prompt) : prompt.slice();
    if (!ids.length) ids = [0];
    const c = this.newCache();
    let lg = null, pos = 0;
    const start = Math.max(0, ids.length - this.cfg.CTX);
    for (let i = start; i < ids.length; i++) lg = this.stepCached(ids[i], pos++, c);
    const out = [];
    for (let i = 0; i < o.tokens; i++) {
      const id = TinyTransformer.pick(lg, o);
      out.push(id);
      if (o.stop && o.stop.indexOf(id) >= 0) break;
      if (pos >= this.cfg.CTX) {
        const tail = ids.concat(out).slice(-(this.cfg.CTX - 1));
        const nc = this.newCache(); let p2 = 0;
        for (const t of tail) lg = this.stepCached(t, p2++, nc);
        c.k = nc.k; c.v = nc.v; pos = p2;
      }
      lg = this.stepCached(id, pos++, c);
    }
    return { ids: out, text: this.tok.decode(out) };
  }

  /* ---------- speculative decoding (Leviathan et al. 2023) ----------
     draft proposes γ tokens, target verifies them in ONE parallel pass.
     Acceptance: min(1, p_target/p_draft); on reject sample the residual. */
  speculate(draft, prompt, opts) {
    const o = Object.assign({ tokens: 60, gamma: 4, temp: 0.8 }, opts);
    if (draft.cfg.V !== this.cfg.V) throw new Error('vocab mismatch');
    const CTX = this.cfg.CTX, g = Math.min(o.gamma, CTX - 2);
    let seq = typeof prompt === 'string' ? this.tok.encode(prompt) : prompt.slice();
    if (!seq.length) seq = [0];
    const out = []; let cycles = 0, accepted = 0;

    while (out.length < o.tokens) {
      const base = seq.slice(-(CTX - g - 1));
      const drafts = [], qps = [];
      let dseq = base.slice();
      for (let i = 0; i < g; i++) {
        const win = dseq.slice(-draft.cfg.CTX);
        const lg = draft.forward(win, false);
        const row = lg.subarray((win.length - 1) * draft.cfg.V, win.length * draft.cfg.V);
        const p = this.probsFrom(row, o.temp);
        const x = TinyTransformer.pick(row, o);
        drafts.push(x); qps.push(p); dseq.push(x);
      }
      const full = base.concat(drafts);
      const off = Math.max(0, full.length - CTX);
      const win = full.slice(off);
      const lgT = this.forward(win, false);
      const first = base.length - 1 - off;
      const tps = [];
      for (let i = 0; i <= g; i++) {
        const at = first + i;
        if (at < 0 || at >= win.length) { tps.push(null); continue; }
        tps.push(this.probsFrom(lgT.subarray(at * this.cfg.V, (at + 1) * this.cfg.V), o.temp));
      }
      let allOk = true;
      for (let i = 0; i < g; i++) {
        const p = tps[i], q = qps[i], x = drafts[i];
        if (!p) { allOk = false; break; }
        if (Math.random() < Math.min(1, p[x] / (q[x] + 1e-12))) {
          seq.push(x); out.push(x); accepted++;
        } else {
          const r = new Float32Array(p.length); let Z = 0;
          for (let c = 0; c < p.length; c++) { r[c] = Math.max(0, p[c] - q[c]); Z += r[c]; }
          let pick = x;
          if (Z > 1e-12) {
            let rr = Math.random() * Z, a = 0;
            for (let c = 0; c < r.length; c++) { a += r[c]; if (rr <= a) { pick = c; break; } }
          }
          seq.push(pick); out.push(pick); allOk = false; break;
        }
      }
      if (allOk && tps[g]) {
        const b = TinyTransformer.pick(tps[g], { temp: 0 });
        seq.push(b); out.push(b); accepted++;
      }
      cycles++;
      if (cycles > o.tokens * 4) break;
    }
    const ids = out.slice(0, o.tokens);
    return { ids, text: this.tok.decode(ids), cycles, accepted,
             tokensPerCycle: +(ids.length / cycles).toFixed(2) };
  }

  /* ---------- evaluation ---------- */
  _lossOnly(ids, tgt) {
    const { V, zLoss, softCap } = this.cfg, T = ids.length;
    const lg = this.forward(ids, false);
    let loss = 0;
    for (let t = 0; t < T; t++) {
      const o = t * V;
      let mx = -Infinity;
      for (let c = 0; c < V; c++) if (lg[o + c] > mx) mx = lg[o + c];
      let Z = 0;
      for (let c = 0; c < V; c++) Z += TableMath.exp(lg[o + c] - mx);
      const logZ = Math.log(Z);
      loss += -(lg[o + tgt[t]] - mx - logZ);
      if (zLoss) loss += zLoss * logZ * logZ;
    }
    return loss / T;
  }
  evalLoss(text, seq) {
    const T = seq || this.cfg.CTX, d = this.tok.encode(text);
    if (d.length < T + 2) return NaN;
    return this._lossOnly(d.slice(0, T), d.slice(1, T + 1));
  }
  perplexity(text, seq) { return Math.exp(this.evalLoss(text, seq)); }

  /* ---------- SELF-AUDIT: analytic vs numeric gradients ----------
     Float32 central differences; eps 1e-2 keeps rounding noise below
     truncation error. Relative tolerance 5% is honest for f32.        */
  checkGradients(opts) {
    const o = Object.assign({ samples: 24, eps: 1e-2, tol: 0.05, seedLen: 8 }, opts);
    const wasTernary = this.cfg.ternary;
    if (wasTernary) this.enableTernary(false);
    const T = Math.min(o.seedLen, this.cfg.CTX);
    const ids = [], tgt = [];
    for (let i = 0; i < T; i++) { ids.push((Math.random() * this.cfg.V) | 0); tgt.push((Math.random() * this.cfg.V) | 0); }
    this.zeroGrad();
    this.lossAndGrad(ids, tgt, 1 / T);
    const ana = this.G.slice(0);
    const rows = []; let worst = 0, fails = 0;
    const eps = o.eps;
    for (let s = 0; s < o.samples; s++) {
      const t = this.tensors[(Math.random() * this.tensors.length) | 0];
      const i = t.off + ((Math.random() * t.len) | 0);
      const old = this.P[i];
      this.P[i] = old + eps; const lp = this._lossOnly(ids, tgt);
      this.P[i] = old - eps; const lm = this._lossOnly(ids, tgt);
      this.P[i] = old;
      const num = (lp - lm) / (2 * eps), a = ana[i];
      const rel = Math.abs(num - a) / Math.max(1e-4, Math.abs(num) + Math.abs(a));
      if (rel > worst) worst = rel;
      const ok = rel <= o.tol;
      if (!ok) fails++;
      rows.push({ tensor: t.name, index: i - t.off, analytic: +a.toFixed(6),
                  numeric: +num.toFixed(6), relErr: +rel.toFixed(4), ok });
    }
    if (wasTernary) this.enableTernary(true);
    return { passed: fails === 0, worstRelErr: +worst.toFixed(4), samples: o.samples, rows };
  }

  /* ---------- export ---------- */
  save(fmt) {
    const meta = { cfg: this.cfg, tok: this.tok.save(), step: this.step, nParams: this.nParams };
    if (fmt === 'int8') {
      let mx = 0;
      for (let i = 0; i < this.nParams; i++) { const a = Math.abs(this.P[i]); if (a > mx) mx = a; }
      const scale = mx / 127 || 1, q = new Int8Array(this.nParams);
      for (let i = 0; i < this.nParams; i++) q[i] = Math.max(-127, Math.min(127, Math.round(this.P[i] / scale)));
      return pack({ fmt: 'int8', meta, scale }, q.buffer);
    }
    if (fmt === 'ternary') return this._saveTernary(meta);
    return pack({ fmt: 'f32', meta }, this.P.buffer.slice(0));
  }
  _saveTernary(meta) {
    const P = this.P, chunks = []; let total = 0;
    const tensors = [];
    const push = b => { chunks.push(b); total += b.byteLength; };
    for (const t of this.tensors) {
      if (t.kind === 'body') {
        let sum = 0;
        for (let i = 0; i < t.len; i++) sum += Math.abs(P[t.off + i]);
        const a = (sum / t.len) || 1e-8;
        const packed = new Uint8Array(Math.ceil(t.len / 5));   // 3^5=243 ≤ 256
        for (let i = 0; i < t.len; i += 5) {
          let acc = 0, mul = 1;
          for (let j = 0; j < 5 && i + j < t.len; j++) {
            const r = Math.round(P[t.off + i + j] / a);
            acc += (r > 0 ? 2 : r < 0 ? 0 : 1) * mul; mul *= 3;
          }
          packed[(i / 5) | 0] = acc;
        }
        tensors.push({ ...t, kind: 'ternary', alpha: a, byteOff: total });
        push(packed.buffer);
      } else if (t.kind === 'emb') {
        let mx = 0;
        for (let i = 0; i < t.len; i++) { const v = Math.abs(P[t.off + i]); if (v > mx) mx = v; }
        const sc = mx / 127 || 1, q = new Int8Array(t.len);
        for (let i = 0; i < t.len; i++) q[i] = Math.round(P[t.off + i] / sc);
        tensors.push({ ...t, kind: 'int8', scale: sc, byteOff: total });
        push(q.buffer);
      } else {
        tensors.push({ ...t, kind: 'f32', byteOff: total });
        push(P.slice(t.off, t.off + t.len).buffer);
      }
    }
    const body = new Uint8Array(total); let o = 0;
    for (const c of chunks) { body.set(new Uint8Array(c), o); o += c.byteLength; }
    return pack({ fmt: 'ternary', meta, tensors }, body.buffer);
  }
  static load(buf) {
    const { head, body } = unpack(buf);
    const tok = head.meta.tok.kind === 'bpe' ? BPETokenizer.load(head.meta.tok) : ByteTokenizer.load();
    const m = new TinyTransformer(head.meta.cfg, tok);
    m.step = head.meta.step || 0;
    if (head.fmt === 'f32') m.P.set(new Float32Array(body));
    else if (head.fmt === 'int8') {
      const q = new Int8Array(body);
      for (let i = 0; i < m.nParams; i++) m.P[i] = q[i] * head.scale;
    } else {
      const bytes = new Uint8Array(body);
      for (const t of head.tensors) {
        if (t.kind === 'int8') {
          const q = new Int8Array(body, t.byteOff, t.len);
          for (let i = 0; i < t.len; i++) m.P[t.off + i] = q[i] * t.scale;
        } else if (t.kind === 'f32') {
          m.P.set(new Float32Array(body.slice(t.byteOff, t.byteOff + t.len * 4)), t.off);
        } else {
          for (let i = 0; i < t.len; i++) {
            const byte = bytes[t.byteOff + ((i / 5) | 0)];
            const trit = ((byte / Math.pow(3, i % 5)) | 0) % 3;
            m.P[t.off + i] = trit === 2 ? t.alpha : trit === 0 ? -t.alpha : 0;
          }
        }
      }
      m.cfg.ternary = false; m.Q = m.P;   // weights already quantised
    }
    m.M.fill(0); m.Vm.fill(0);
    return m;
  }

  info() {
    return {
      name: 'tinytransformer', version: TinyTransformer.version,
      params: this.nParams,
      f32MB: +(this.nParams * 4 / 1048576).toFixed(3),
      trainMB: +(this.nParams * 16 / 1048576).toFixed(2),
      kvMB: +(2 * this.cfg.L * this.cfg.CTX * this.KV * 4 / 1048576).toFixed(3),
      tablesKB: +(TableMath.bytes() / 1024).toFixed(1),
      F: this.F, HD: this.HD, group: this.group,
      cfg: this.cfg, tokenizer: this.tok.kind, step: this.step
    };
  }
}

/* ══════════════════════════════════════════════════════════════
   helpers
   ══════════════════════════════════════════════════════════════ */
let _spare = null;
function gauss() {
  if (_spare !== null) { const s = _spare; _spare = null; return s; }
  let u, v, s;
  do { u = Math.random() * 2 - 1; v = Math.random() * 2 - 1; s = u * u + v * v; } while (s >= 1 || s === 0);
  const f = Math.sqrt(-2 * Math.log(s) / s);
  _spare = v * f; return u * f;
}
const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
const sleep = ms => new Promise(r => setTimeout(r, ms));

function pack(head, bodyBuf) {
  const json = _enc.encode(JSON.stringify(head));
  const out = new Uint8Array(8 + json.length + bodyBuf.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x54543032, false);            // 'TT02'
  dv.setUint32(4, json.length, false);
  out.set(json, 8);
  out.set(new Uint8Array(bodyBuf), 8 + json.length);
  return out.buffer;
}
function unpack(buf) {
  const u = new Uint8Array(buf), dv = new DataView(buf);
  if (dv.getUint32(0, false) !== 0x54543032) throw new Error('not a tinytransformer v2 file');
  const hl = dv.getUint32(4, false);
  return { head: JSON.parse(_dec.decode(u.subarray(8, 8 + hl))), body: buf.slice(8 + hl) };
}

/* ══════════════════════════════════════════════════════════════
   it IS the transformer
   ══════════════════════════════════════════════════════════════ */
TinyTransformer.version   = '2.0.0';
TinyTransformer.presets   = presets;
TinyTransformer.TableMath = TableMath;
TinyTransformer.Tokenizer = { Byte: ByteTokenizer, BPE: BPETokenizer };
TinyTransformer.pack      = pack;
TinyTransformer.unpack    = unpack;

return TinyTransformer;
});