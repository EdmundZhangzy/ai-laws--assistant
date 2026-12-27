// Closed corpus: gold IDs are read only by validation and scoring.
export const domains = ['marriage', 'labor', 'contract', 'traffic', 'housing', 'consumer', 'general'];
export const K = 5;
export const budget = 160;

export function validate({ documents, queries }) {
  const ids = new Map();
  const seen = new Set(), texts = new Set();
  for (const d of documents) {
    const law = ({ labor: 'LCL', consumer: 'CPL' })[d.domain] ?? 'CC';
    if (!domains.includes(d.domain) || !new RegExp('^' + law + '-[1-9][0-9]*$').test(d.id)
        || ids.has(d.id) || !d.text.trim() || !d.note?.trim() || d.note === d.text) throw Error('Invalid document ' + d.id);
    ids.set(d.id, d.domain);
  }
  for (const q of queries) {
    if (!q.id || seen.has(q.id) || !q.text.trim() || texts.has(q.text)
        || !domains.includes(q.domain) || !Array.isArray(q.gold) || !q.gold.length
        || new Set(q.gold).size !== q.gold.length
        || q.gold.some(id => ids.get(id) !== q.domain)) throw Error('Invalid query ' + q.id);
    seen.add(q.id);
    texts.add(q.text);
  }
  if (domains.some(d => !queries.some(q => q.domain === d))) throw Error('Missing domain');
}

function features(text) {
  const terms = new Map();
  let size = 0;
  function add(t) {
    terms.set(t, (terms.get(t) ?? 0) + 1);
    ++size;
  }
  for (const span of text.normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []) {
    const chars = [...span];
    chars.forEach((ch, i) => {
      add(ch);
      if (i) add(chars[i - 1] + ch);
    });
  }
  return { terms, size };
}

const byScore = (a, b) => b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

export function fuse(lists, offset = 60) {
  const merged = new Map();
  for (const list of lists) {
    list.forEach(({ id, domain }, i) => {
      if (!merged.has(id)) merged.set(id, { id, domain, score: 0 });
      merged.get(id).score += 1 / (offset + i + 1);
    });
  }
  return [...merged.values()].sort(byScore);
}

export function buildIndex(documents) {
  const entries = documents.map(d => ({ ...d, ...features(d.text) }));
  const n = entries.length, df = new Map();
  const avg = entries.reduce((sum, d) => sum + d.size, 0) / n;
  for (const d of entries)
    for (const term of d.terms.keys()) df.set(term, (df.get(term) ?? 0) + 1);

  function vector(terms) {
    const v = new Map();
    let sq = 0;
    for (const [t, tf] of terms) {
      const weight = (1 + Math.log(tf)) * (1 + Math.log((n + 1) / ((df.get(t) ?? 0) + 1)));
      v.set(t, weight);
      sq += weight * weight;
    }
    for (const [t, w] of v) v.set(t, w / Math.sqrt(sq));
    return v;
  }
  for (const d of entries) d.v = vector(d.terms);

  // Filtering never rebuilds IDF. The caller provides the scene, not the gold IDs.
  return function rank(text, scene = 'general', method = 'tfidf') {
    if (!domains.includes(scene)) throw Error('Unknown scene');
    if (method === 'rrf') return fuse([rank(text, scene), rank(text, scene, 'bm25')]);
    if (method !== 'tfidf' && method !== 'bm25') throw Error('Unknown method');
    const query = features(text);
    const weights = method === 'tfidf' ? vector(query.terms) : query.terms;
    const matches = [];
    for (const d of entries) {
      if (scene !== 'general' && scene !== d.domain) continue;
      let score = 0;
      for (const [term, weight] of weights) {
        const tf = d.terms.get(term);
        if (!tf) continue;
        if (method === 'tfidf') score += weight * d.v.get(term);
        else {
          const freq = df.get(term);
          const idf = Math.log(1 + (n - freq + 0.5) / (freq + 0.5));
          score += weight * idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * d.size / avg));
        }
      }
      if (score > 0) matches.push({ id: d.id, domain: d.domain, score });
    }
    return matches.sort(byScore);
  };
}

export function evaluate(queries, retrieve, threshold = 0) {
  let recall = 0, mrr = 0, ndcg = 0, empty = 0, hits = 0, count = 0, foreign = 0;
  const gain = i => 1 / Math.log2(i + 2);
  for (const q of queries) {
    const top = retrieve(q.text, q.domain).filter(d => d.score >= threshold).slice(0, K);
    const gold = new Set(q.gold);
    if (!top.length) ++empty;
    count += top.length;
    let found = 0, dcg = 0;
    top.forEach((d, i) => {
      if (d.domain !== q.domain) ++foreign;
      if (gold.has(d.id)) {
        if (!found) mrr += 1 / (i + 1);
        ++found;
        dcg += gain(i);
      }
    });
    hits += found;
    recall += found / gold.size;
    ndcg += dcg / q.gold.slice(0, K).reduce((s, _, i) => s + gain(i), 0);
  }
  const n = queries.length;
  return { recall: recall / n, mrr: mrr / n, ndcg: ndcg / n, empty: empty / n,
    precision: count ? hits / count : null, pollution: count ? foreign / count : null,
    hits, count };
}

// One summarized turn per concept. Every history contains the same evidence.
// Shuffle with a fixed seed, independent of all relevance judgments.
export function history(documents, seed) {
  const turns = documents.map(({ id, note: text }) => {
    const note = '[' + id + '] ' + text + '\n';
    return { id, note, cost: [...note].length };
  });
  for (let i = turns.length - 1; i > 0; --i) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    const j = Math.floor((seed / 2 ** 32) * (i + 1));
    [turns[i], turns[j]] = [turns[j], turns[i]];
  }
  return turns;
}

// Recent = contiguous suffix. Relevant = greedy packing, then chronological order.
export function select(turns, limit, ranking = null) {
  const chosen = new Set();
  let used = 0;
  if (ranking === null) {
    for (let i = turns.length - 1; i >= 0; --i) {
      if (used + turns[i].cost > limit) break;
      chosen.add(turns[i].id);
      used += turns[i].cost;
    }
  } else {
    const costs = new Map(turns.map(t => [t.id, t.cost]));
    for (const { id } of ranking) {
      if (costs.has(id) && !chosen.has(id) && used + costs.get(id) <= limit) {
        chosen.add(id);
        used += costs.get(id);
      }
    }
  }
  return { used, turns: turns.filter(t => chosen.has(t.id)) };
}

export function percentile95(values) {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.ceil(sorted.length * 0.95) - 1];
}
