import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { validate, domains, buildIndex, fuse, evaluate, history, select, budget, percentile95 } from './core.mjs';

const dataset = JSON.parse(readFileSync(new URL('./dataset.json', import.meta.url), 'utf8'));
const { documents, queries } = dataset;
const rank = buildIndex(documents);
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-10, a + ' != ' + b);
const fixture = [{ id: 'x', text: '工资', domain: 'labor' }, { id: 'y', text: '租金', domain: 'housing' }];

test('7 domains, 63 topics, 140 unique questions, 154 labels', () => {
  validate(dataset);
  for (const domain of domains) {
    assert.equal(documents.filter(d => d.domain === domain).length, 9);
    const subset = queries.filter(q => q.domain === domain);
    assert.equal(subset.length, 20);
    assert.equal(subset.filter(q => q.gold.length === 2).length, 2);
  }
  assert.equal(queries.flatMap(q => q.gold).length, 154);
  assert.equal(new Set(documents.map(d => d.note)).size, documents.length);
  assert.ok(documents.every(d => queries.some(q => q.gold.includes(d.id))));
});

test('bad IDs, repeated labels, wrong domain and duplicate questions fail', () => {
  for (const gold of [['missing'], ['CC-1049', 'CC-1049'], ['LCL-10']]) {
    const bad = structuredClone(dataset);
    bad.queries[0].gold = gold;
    assert.throws(() => validate(bad));
  }
  assert.throws(() => validate({ documents, queries: [...queries, queries[0]] }));
});

test('cosine identity, BM25 score, no match and stable tie order', () => {
  const search = buildIndex(fixture);
  near(search('工资')[0].score, 1);
  near(search('工资', 'general', 'bm25')[0].score, 3 * Math.log(2));
  for (const method of ['tfidf', 'bm25', 'rrf']) {
    assert.deepEqual(search('无关', 'general', method), []);
    assert.deepEqual(search('租金、工资', 'general', method).map(d => d.id), ['x', 'y']);
  }
  assert.throws(() => search('工资', 'unknown'));
  assert.throws(() => search('工资', 'labor', 'unknown'));
});

test('routing filters global scores, general searches every domain', () => {
  for (const { text, domain } of queries) {
    const full = rank(text, 'general');
    assert.deepEqual(rank(text, domain), full.filter(d => domain === 'general' || d.domain === domain));
  }
  assert.ok(rank('租金').some(d => d.domain === 'housing'));
  assert.deepEqual(buildIndex(fixture)('工资', 'housing'), []);
});

test('RRF counts each rank once and deduplicates across both lists', () => {
  const rr = fuse([fixture, [fixture[1]]]);
  assert.deepEqual(rr.map(d => d.id), ['y', 'x']);
  near(rr[0].score, 1/62 + 1/61);
});

test('binary NDCG, multi-label macro recall, micro precision, foreign hits and cutoff', () => {
  const q = { text: 'a', domain: 'labor', gold: ['x', 'z'] };
  const list = ['a','x','b','c','d','z'].map((id, i) => ({
    id, domain: i === 0 ? 'consumer' : 'labor', score: 1 / (i + 1)
  }));
  const m = evaluate([q, { ...q, text: 'empty' }], t => t === 'a' ? list : []);
  near(m.recall, 0.25);
  near(m.mrr, 0.25);
  near(m.precision, 0.2);
  near(m.pollution, 0.2);
  near(m.empty, 0.5);
  near(m.ndcg, (1 / Math.log2(3)) / (1 + 1 / Math.log2(3)) / 2);
  assert.equal(evaluate([q], () => list, 0.5).hits, 1);
  assert.equal(evaluate([q], () => [], 0).precision, null);
});

test('threshold does not increase recall or decrease empty rate', () => {
  let prev = evaluate(queries, text => rank(text));
  for (const t of [0.15, 0.20, 0.30, 0.45, 0.50, 0.60]) {
    const m = evaluate(queries, text => rank(text), t);
    assert.ok(m.recall <= prev.recall && m.empty >= prev.empty && m.count <= prev.count);
    prev = m;
  }
});

test('all seven domains return distinct, ordered, positive-scoring documents', () => {
  for (const q of queries) for (const method of ['tfidf', 'bm25', 'rrf']) {
    const result = rank(q.text, 'general', method);
    assert.equal(new Set(result.map(d => d.id)).size, result.length);
    assert.ok(result.every((d, i) => Number.isFinite(d.score) && d.score > 0 &&
      (!i || result[i - 1].score >= d.score)));
  }
});

test('memory: exact boundary, suffix, chronological packing, no duplicate charge', () => {
  const turns = [{id:'a',cost:2}, {id:'b',cost:6}, {id:'c',cost:3}];
  assert.deepEqual(select(turns, 5).turns, [turns[2]]);
  assert.equal(select(turns, 2).used, 0);
  const pick = select(turns, 5, [turns[2], turns[2], turns[1], turns[0]]);
  assert.equal(pick.used, 5);
  assert.deepEqual(pick.turns, [turns[0], turns[2]]);
});

test('history seed, independent notes, citation overhead and budget on every query', () => {
  const notes = buildIndex(documents.map(d => ({ ...d, text: d.note })));
  assert.deepEqual(history(documents, 1), history(documents, 1));
  assert.notDeepEqual(history(documents, 1), history(documents, 2));
  for (const [i, q] of queries.entries()) {
    const turns = history(documents, Math.imul(i + 1, 2654435761));
    for (const choice of [select(turns, budget), select(turns, budget, notes(q.text))]) {
      assert.equal(choice.used, [...choice.turns.map(t => t.note).join('')].length);
      assert.ok(choice.used <= budget);
    }
  }
});

test('P95 uses nearest rank without mutating the sample', () => {
  const values = Array.from({length: 100}, (_, i) => 100 - i);
  assert.equal(percentile95(values), 95);
  assert.equal(values[0], 100);
});
