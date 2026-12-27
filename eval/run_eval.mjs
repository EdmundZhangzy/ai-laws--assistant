import { readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { performance } from 'node:perf_hooks';
import { buildIndex, evaluate, validate, history, select, budget, percentile95 } from './core.mjs';

const raw = readFileSync(new URL('./dataset.json', import.meta.url), 'utf8');
const data = JSON.parse(raw);
validate(data);
const { documents, queries } = data;
const rank = buildIndex(documents);
const full = text => rank(text);
const tf = evaluate(queries, full);
const routed = evaluate(queries, rank);
const bm = evaluate(queries, text => rank(text, 'general', 'bm25'));
const rrf = evaluate(queries, text => rank(text, 'general', 'rrf'));
const thresholds = [0, 0.15, 0.20, 0.30, 0.45, 0.50, 0.60];
const sweep = thresholds.map(t => [t, evaluate(queries, full, t)]);

// Index only independent conversational summaries, never their citation strings.
const recallNotes = buildIndex(documents.map(({ id, domain, note }) => ({ id, domain, text: note })));
const histories = queries.map((_, i) => history(documents, Math.imul(i + 1, 2654435761)));
const rounds = 10;
const timing = [[], []];
const metrics = [0, 1].map(() => ({ hit: 0, total: 0, used: 0, complete: 0 }));
const sum = xs => xs.reduce((a, b) => a + b, 0);
const avg = xs => sum(xs) / xs.length;

// One untimed warm-up pass. Rotate the order of both methods on each query.
for (let pass = -1; pass < rounds; ++pass) {
  queries.forEach((q, i) => {
    const turns = histories[i];
    for (let j = 0; j < 2; ++j) {
      const m = (pass + i + j + 2) % 2;
      const start = performance.now();
      const choice = select(turns, budget, m ? recallNotes(q.text) : null);
      const us = (performance.now() - start) * 1000;
      if (pass >= 0) timing[m].push(us);
      if (pass !== 0) continue;
      const record = metrics[m];
      const ids = new Set(choice.turns.map(t => t.id));
      record.hit += q.gold.every(id => ids.has(id)) ? 1 : 0;
      record.total += sum(turns.map(t => t.cost));
      record.used += choice.used;
      record.complete += q.gold.filter(id => ids.has(id)).length;
    }
  });
}

const pct = v => v === null ? '—' : (v * 100).toFixed(2) + '%';
const fmt = v => v.toFixed(4);
const n = queries.length;
const labels = sum(queries.map(q => q.gold.length));
const rows = [];
const add = (...lines) => rows.push(...lines);
const codes = queries.map(q => q.domain);
const digest = createHash('sha256').update(raw.replaceAll('\r\n','\n')).digest('hex');
add('# 离线检索与记忆消融报告', '',
  '运行环境 Node.js ' + process.version + ' · ' + process.platform + '/' + process.arch +
  '。执行 `node eval/run_eval.mjs` 可重新生成本页。',
  '', '数据集 SHA-256（LF） `' + digest + '`', '',
  documents.length + ' 条合成法条主题，' + n + ' 个问题，' + labels +
  ' 个相关性标注。领域分布如下。', '',
  [...new Set(codes)].map(d => d + ' × ' + codes.filter(c => c === d).length).join(' · '),
  '', '## 1. 路由消融', '',
  '固定 TF-IDF，固定全局 IDF，仅改变可见候选。专业场景使用已知正确分类，综合场景搜索全部领域。', '',
  '| 候选范围 | Recall@5 | MRR@5 | 跨域污染率 | 返回数 |',
  '|---|---:|---:|---:|---:|');
for (const [name, v] of [['全量单库', tf], ['按场景路由', routed]])
  add('| ' + [name, pct(v.recall), fmt(v.mrr), pct(v.pollution), v.count].join(' | ') + ' |');
add('', '跨域污染按返回条目计。综合题仍以综合域为目标，故即使专业题全部路由正确，也可能出现跨域返回。',
  '', '## 2. 排序消融', '', '全量候选，不设场景限制或额外分数门槛。', '',
  '| 排序 | Recall@5 | MRR@5 | NDCG@5 |', '|---|---:|---:|---:|');
for (const [name, v] of [['字符 TF-IDF', tf], ['BM25', bm], ['双路 RRF', rrf]])
  add('| ' + [name, pct(v.recall), fmt(v.mrr), fmt(v.ndcg)].join(' | ') + ' |');
add('', '## 3. 阈值扫描', '', '只扫描全库 TF-IDF 余弦分数。空召回是拒答代理指标，测试集全部有答案。', '',
  '| 阈值 | Recall@5 | 返回精确率 | 命中/返回 | 空召回率 |',
  '|---:|---:|---:|---:|---:|');
for (const [t, v] of sweep)
  add('| ' + [t.toFixed(2), pct(v.recall), pct(v.precision), v.hits + '/' + v.count, pct(v.empty)].join(' | ') + ' |');
add('', '## 4. 固定预算记忆选择', '',
  '每段历史 ' + documents.length + ' 轮，每轮一条合成摘要。预算 ' + budget +
  ' 个 Unicode 码点，含编号和分隔符。每个策略测量 ' + timing[0].length + ' 次。', '',
  '| 策略 | 全部依据命中率 | 依据覆盖数 | 平均用量 | 压缩率 | 平均 μs | P95 μs |',
  '|---|---:|---:|---:|---:|---:|---:|');
metrics.forEach((m, i) => {
  add('| ' + [i ? '相关性选择' : '最近轮滑窗', pct(m.hit / n), m.complete + '/' + labels,
    (m.used / n).toFixed(1), pct(1 - m.used / m.total), avg(timing[i]).toFixed(2),
    percentile95(timing[i]).toFixed(2)].join(' | ') + ' |');
});
add('', '仅测已驻留内存的选择过程，相关性策略包含查询向量、打分、排序和装入预算。计时会波动。',
  '', '## 未命中示例', '',
  '以下按原始顺序取前三个全库 TF-IDF 未找全依据的样本，便于检查同义改写和跨域干扰。', '',
  '| 样本 | 问题 | 标注 | 实际前五 |', '|---|---|---|---|');
let shown = 0;
for (const q of queries) {
  const ids = full(q.text).slice(0, 5).map(d => d.id);
  if (q.gold.every(id => ids.includes(id))) continue;
  add('| ' + [q.id, q.text, q.gold.join(', '), ids.join(', ')].join(' | ') + ' |');
  if (++shown === 3) break;
}
add('', '以上仅为合成基准，不能估计线上 RAGFlow 嵌入检索、模型生成质量或真实咨询风险。详见[方法与边界](README.md)。');
const report = rows.join('\n') + '\n';
writeFileSync(new URL('./EVAL_REPORT.md', import.meta.url), report);
process.stdout.write(report);
