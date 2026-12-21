// Browser inference for the WiLI-2018 character-level Transformer (int8 ONNX).
// Tokenisation mirrors `encode()` in the notebook exactly:
//   NFC normalisation -> split into Unicode code points -> lookup (unknown -> <unk>)
//   -> truncate to max_len code points -> never empty (an empty input becomes [<unk>]).
"use strict";

const state = { session: null, stoi: null, vocab: null, labels: null, common: null };

function encode(text) {
  const { stoi, vocab } = state;
  const chars = Array.from(text.normalize(vocab.normalization)); // code points, not UTF-16 units
  const ids = chars.slice(0, vocab.max_len).map(c => (stoi.has(c) ? stoi.get(c) : vocab.unk));
  return ids.length ? ids : [vocab.unk];
}

// An ONNX Runtime Web session cannot run two inputs at once, so calls are queued one after another.
let queue = Promise.resolve();
function logits(ids) {
  const run = async () => {
    const input = new ort.Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, ids.length]);
    const out = await state.session.run({ input_ids: input });
    return Array.from(out.logits.data);
  };
  const result = queue.then(run);
  queue = result.catch(() => {});
  return result;
}

function softmax(z) {
  const m = Math.max(...z);
  const e = z.map(v => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}

const $ = id => document.getElementById(id);

// "Common languages only": the model still scores all 235 classes; the filter keeps the logits of the
// languages in common_languages.json and renormalises the softmax over them. No retraining involved.
function candidates() {
  return $("common").checked ? state.common : state.labels.map((_, i) => i);
}

function render(probs, classes) {
  const top = probs.map((p, k) => [p, classes[k]]).sort((a, b) => b[0] - a[0]).slice(0, 5);
  $("preds").innerHTML = top.map(([p, i], r) => {
    const l = state.labels[i];
    return `<div class="name${r ? "" : " top1"}" title="${l.name}">${l.name}<span class="code">${l.code}</span></div>
            <div class="bar"><span style="width:${(p * 100).toFixed(1)}%"></span></div>
            <div class="pct">${(p * 100).toFixed(1)}%</div>`;
  }).join("");
}

let pending = null;
async function classify() {
  if (!state.session) return;
  const text = $("text").value;
  const t0 = performance.now();
  const ids = encode(text);
  const z = await logits(ids);
  const ms = performance.now() - t0;
  const classes = candidates();
  render(softmax(classes.map(i => z[i])), classes);
  $("status").textContent = `${ids.length} characters · ${ms.toFixed(1)} ms · ` +
    `probabilities over ${classes.length} languages`;
}

async function parityCheck() {
  const vectors = await (await fetch("test_vectors.json")).json();
  let maxDiff = 0, idsOk = 0, topOk = 0;
  for (const v of vectors) {
    const ids = encode(v.text);
    if (ids.length === v.ids.length && ids.every((x, i) => x === v.ids[i])) idsOk++;
    const z = await logits(ids);
    z.forEach((x, i) => { maxDiff = Math.max(maxDiff, Math.abs(x - v.logits[i])); });
    const top1 = state.labels[z.indexOf(Math.max(...z))].code;
    if (top1 === v.top5[0]) topOk++;
  }
  // Token ids must match exactly. Logits are compared loosely: int8 activations are quantized at run
  // time and the WASM kernels round differently from the native CPU kernels used in Python.
  const pass = idsOk === vectors.length && topOk === vectors.length && maxDiff < 0.1;
  $("parityOut").innerHTML = `<span class="${pass ? "ok" : "bad"}">${pass ? "PASS" : "FAIL"}</span> · ` +
    `token ids ${idsOk}/${vectors.length} · top-1 ${topOk}/${vectors.length} · max |Δlogit| ${maxDiff.toExponential(2)}`;
  console.log("parity", { idsOk, topOk, maxDiff, n: vectors.length });
  return { idsOk, topOk, maxDiff, n: vectors.length, pass };
}

// Encyclopedic paragraphs (the style of WiLI); each one is classified correctly with and without the
// "Common languages only" switch (checked with model_int8.onnx).
const EXAMPLES = [
  ["Română", "Râul Mureș izvorăște din Munții Hășmaș și străbate Transilvania de la est la vest, trecând prin orașele Târgu Mureș, Alba Iulia și Deva, înainte de a se vărsa în Tisa, pe teritoriul Ungariei. Valea sa a fost locuită încă din Antichitate."],
  ["English", "The film was released in the United States in 1994 and received positive reviews from critics, who praised the performances of the lead actors and the screenplay. It was nominated for seven Academy Awards, including Best Picture, and became one of the most successful films of the year."],
  ["Français", "La Révolution française est une période de bouleversements politiques et sociaux en France, qui commence en 1789 avec la convocation des états généraux. Elle met fin à l'Ancien Régime et proclame la Déclaration des droits de l'homme et du citoyen, dont les principes ont influencé de nombreux pays."],
  ["Deutsch", "Die Stadt liegt am nördlichen Ufer des Flusses und ist seit dem Mittelalter ein wichtiges Handelszentrum der Region. Heute ist sie vor allem für ihre Universität, die gut erhaltene Altstadt und zahlreiche Museen bekannt, die jedes Jahr viele Besucher anziehen."],
  ["Español", "El río nace en las montañas del norte y recorre cerca de doscientos kilómetros antes de desembocar en el mar. A lo largo de su curso se encuentran varios pueblos de origen medieval, y su valle es conocido por la producción de vino y aceite de oliva."],
  ["Italiano", "La città sorge sulla riva destra del fiume, a pochi chilometri dal mare. Fondata in epoca romana, conserva ancora oggi numerosi edifici medievali, tra cui la cattedrale e il palazzo comunale, ed è sede di una delle università più antiche del paese."],
  ["Português", "A cidade está situada na margem esquerda do rio, a cerca de cem quilômetros da capital. Fundada no século dezesseis por colonos portugueses, ela é hoje conhecida pelas suas igrejas barrocas, pela universidade e pelo festival de música que acontece todos os anos."],
  ["Nederlands", "De stad ligt aan de oever van de rivier en was in de middeleeuwen een belangrijk handelscentrum. Tegenwoordig staat zij bekend om haar universiteit, de goed bewaarde historische binnenstad en de vele musea die elk jaar duizenden bezoekers trekken."],
  ["Polski", "Miasto leży nad rzeką, w odległości około stu kilometrów od stolicy. Założone w średniowieczu, słynie dziś z zabytkowego rynku, licznych kościołów oraz uniwersytetu, na którym studiuje co roku kilkadziesiąt tysięcy studentów."],
  ["Русский", "Город расположен на берегу реки, примерно в ста километрах от столицы. Он был основан в средние века и сегодня известен своим университетом, историческим центром и многочисленными музеями, которые ежегодно посещают тысячи туристов."],
  ["Türkçe", "Şehir, nehrin kıyısında, başkente yaklaşık yüz kilometre uzaklıkta yer almaktadır. Orta Çağ'da kurulan şehir, bugün üniversitesi, tarihi çarşısı ve her yıl binlerce ziyaretçiyi çeken müzeleriyle tanınmaktadır."],
  ["Ελληνικά", "Η πόλη βρίσκεται στις όχθες του ποταμού, περίπου εκατό χιλιόμετρα από την πρωτεύουσα. Ιδρύθηκε κατά τον Μεσαίωνα και σήμερα είναι γνωστή για το πανεπιστήμιό της, το ιστορικό κέντρο και τα πολλά μουσεία της."],
  ["日本語", "この町は川の東岸に位置し、首都から約百キロメートル離れている。中世に城下町として発展し、現在は大学や博物館、歴史的な町並みで知られており、毎年多くの観光客が訪れる。"],
  ["Magyar", "A város a folyó partján fekszik, a fővárostól körülbelül száz kilométerre. A középkorban alapították, ma egyeteméről, történelmi belvárosáról és számos múzeumáról ismert, amelyeket évente több ezer turista keres fel."],
  ["Suomi", "Kaupunki sijaitsee joen rannalla noin sadan kilometrin päässä pääkaupungista. Se perustettiin keskiajalla, ja nykyään se tunnetaan yliopistostaan, historiallisesta keskustastaan sekä lukuisista museoistaan, joissa vierailee vuosittain tuhansia matkailijoita."]];

async function main() {
  ort.env.wasm.numThreads = 1;
  const [vocab, labels, common] = await Promise.all(
    ["vocab.json", "labels.json", "common_languages.json"].map(f => fetch(f).then(r => r.json())));
  state.vocab = vocab; state.labels = labels;
  state.common = common.map(code => labels.findIndex(l => l.code === code));
  if (state.common.includes(-1)) throw new Error("common_languages.json contains an unknown language code");
  $("commonCount").textContent = `(${common.length} of ${labels.length})`;
  state.stoi = new Map(vocab.itos.map((c, i) => [c, i]));
  const resp = await fetch("model_int8.onnx");
  const buf = await resp.arrayBuffer();
  const t0 = performance.now();
  state.session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"] });
  $("info").innerHTML = `
    <dt>Model file</dt><dd>model_int8.onnx · ${(buf.byteLength / 2 ** 20).toFixed(2)} MB</dd>
    <dt>Languages</dt><dd>${labels.length}</dd>
    <dt>Vocabulary</dt><dd>${vocab.itos.length.toLocaleString()} characters</dd>
    <dt>Max input</dt><dd>${vocab.max_len} characters</dd>
    <dt>Session init</dt><dd>${(performance.now() - t0).toFixed(0)} ms</dd>
    <dt>Runtime</dt><dd>onnxruntime-web ${ort.env.versions?.web ?? ""} (wasm, 1 thread)</dd>`;
  $("examples").innerHTML = EXAMPLES.map(([name], i) => `<button class="chip" data-i="${i}">${name}</button>`).join("");
  $("examples").querySelectorAll("button").forEach(b =>
    b.addEventListener("click", () => { $("text").value = EXAMPLES[b.dataset.i][1]; classify(); }));
  $("text").addEventListener("input", () => { clearTimeout(pending); pending = setTimeout(classify, 80); });
  $("common").addEventListener("change", classify);
  $("parity").addEventListener("click", parityCheck);
  await classify();
}

main().catch(err => { $("status").textContent = "Error: " + err.message; console.error(err); });
window.parityCheck = parityCheck;
