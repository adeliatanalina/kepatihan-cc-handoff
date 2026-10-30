// Updated deck: original slides kept as images, changed/new slides rebuilt natively in the same style.
const pptxgen = require('pptxgenjs');
const OUT = '5025241002_5025241078_Palpal_Yalmialam_Adelia_Tanalina_Yumna.pptx';
const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5 in
pres.title = 'Reading Kepatihan Notation from Photos';
pres.author = 'Palpal Yalmialam, Adelia Tanalina Yumna';
const P = (v) => v / 150; // px in the 2000 x 1125 reference frame -> inches
const C = { bg: 'E4E0DA', panel: 'F5F3F0', ink: '2B1F18', body: '2E2925', sub: '2F4858', orange: 'B5652B', navy: '2F4858', muted: '6B635C', light: 'D9A066', grey: 'A9A39B' };
const HEAD = 'Montserrat', BODY = 'Inter';
const K = 0.85;
const scaleRuns = (t) => Array.isArray(t) ? t.map((r) => (r.options && r.options.fontSize ? { ...r, options: { ...r.options, fontSize: r.options.fontSize * K } } : r)) : t;
const tb = (s, text, o) => { const op = { isTextBox: true, margin: 0, fontFace: BODY, color: C.body, fontSize: 16, valign: 'top', ...o }; op.fontSize = op.fontSize * K; return s.addText(scaleRuns(text), op); };
const rect = (s, x, y, w, h, color) => s.addShape(pres.shapes.RECTANGLE, { x: P(x), y: P(y), w: P(w), h: P(h), fill: { color }, line: { type: 'none' } });
const pageImg = (n) => { const s = pres.addSlide(); s.background = { color: C.bg }; s.addImage({ path: `pages/p-${String(n).padStart(2, '0')}.png`, x: 0, y: 0, w: 13.333, h: 7.5 }); return s; };
const renumber = (s, num) => { rect(s, 1780, 25, 120, 62, C.panel); tb(s, String(num), { x: P(1700), y: P(35), w: P(187), h: P(42), fontSize: 17, align: 'right', valign: 'middle' }); };
const header = (s, num) => {
  rect(s, 0, 0, 2000, 112, C.panel);
  tb(s, 'Reading Kepatihan Notation from Photos', { x: P(112), y: P(35), w: P(1200), h: P(42), fontSize: 17, valign: 'middle' });
  tb(s, String(num), { x: P(1700), y: P(35), w: P(187), h: P(42), fontSize: 17, align: 'right', valign: 'middle' });
};
const native = (num, title, sub, o = {}) => {
  const s = pres.addSlide(); s.background = { color: C.bg }; header(s, num);
  if (title) tb(s, title, { x: P(112), y: P(150), w: P(1700), h: P(110), fontFace: HEAD, bold: true, fontSize: 47, color: C.ink, valign: 'middle', ...(o.title || {}) });
  if (sub) tb(s, sub, { x: P(112), y: P(268), w: P(1780), h: P(52), fontSize: 22, color: C.sub, valign: 'middle', ...(o.sub || {}) });
  return s;
};
const label = (s, text, x, y, w, color) => { rect(s, x, y, w, 63, color); tb(s, text, { x: P(x + 27), y: P(y), w: P(w - 40), h: P(63), fontSize: 18, bold: true, color: 'FFFFFF', valign: 'middle' }); };
const pill = (s, x, y, w, num, text, color) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: P(x), y: P(y), w: P(w), h: P(93), rectRadius: P(46), fill: { color }, line: { type: 'none' } });
  s.addShape(pres.shapes.OVAL, { x: P(x + 11), y: P(y + 10), w: P(73), h: P(73), fill: { color: C.panel }, line: { type: 'none' } });
  tb(s, num, { x: P(x + 11), y: P(y + 10), w: P(73), h: P(73), fontSize: 18, bold: true, color: C.ink, align: 'center', valign: 'middle' });
  tb(s, text, { x: P(x + 107), y: P(y), w: P(w - 120), h: P(93), fontSize: 19, bold: true, color: 'FFFFFF', valign: 'middle' });
};
const numCircle = (s, x, y, num, d = 78, fill = C.bg, color = C.ink) => {
  s.addShape(pres.shapes.OVAL, { x: P(x), y: P(y), w: P(d), h: P(d), fill: { color: fill }, line: { type: 'none' } });
  tb(s, num, { x: P(x), y: P(y), w: P(d), h: P(d), fontSize: 20, bold: true, color, align: 'center', valign: 'middle' });
};
const imgFit = (s, path, pw, ph, x, y, w, h) => { const r = Math.min(w / pw, h / ph); s.addImage({ path, x: P(x + (w - pw * r) / 2), y: P(y + (h - ph * r) / 2), w: P(pw * r), h: P(ph * r) }); };

// 1-3 unchanged
pageImg(1); pageImg(2); pageImg(3);

// 4 PROBLEM STATEMENT (updated: RQ2 is now printed -> handwritten)
{
  const s = native(4, null, null);
  s.addImage({ path: 'img/ps_photo.png', x: P(112), y: P(168), w: P(840), h: P(382) });
  tb(s, 'Problem\nStatement', { x: P(1028), y: P(160), w: P(860), h: P(200), fontFace: HEAD, bold: true, fontSize: 46, color: C.ink, valign: 'top', lineSpacingMultiple: 0.95 });
  tb(s, 'Three research questions', { x: P(1028), y: P(390), w: P(860), h: P(52), fontSize: 22, color: C.sub, valign: 'middle' });
  const Q = [
    ['01', 'Synthetic to real', C.orange, 'How accurate is a detector trained only on auto-labelled synthetic images when it reads real photos?', 'Measured on clean renders, degraded renders and phone photos of printed pages.'],
    ['02', 'Printed to handwritten', C.navy, 'How much accuracy is lost when the same model reads handwritten kepatihan, and why?', '7 writers, 21 pages. Error analysis per symbol type and per writer.'],
    ['03', 'Dedicated vs general', C.orange, 'Does a dedicated model beat a general multimodal model?', 'Comparison with ChatGPT on the same photos with the same metrics.'],
  ];
  Q.forEach(([n, h, col, q, d], i) => {
    const x = 112 + i * 604.5;
    pill(s, x, 585, 567, n, h, col);
    rect(s, x, 702, 567, 325, C.panel);
    tb(s, [{ text: q, options: { bold: true, color: C.ink, breakLine: true } }, { text: d, options: { color: C.muted } }], { x: P(x + 45), y: P(735), w: P(480), h: P(270), fontSize: 17, lineSpacingMultiple: 1.0 });
  });
}

// 5 OBJECTIVES AND BENEFITS (updated objective 04)
{
  const s = native(5, 'Objectives and Benefits', 'What the work sets out to do, and who it helps');
  const col = (x, head, color, icon, items) => {
    rect(s, x, 375, 869, 652, C.panel);
    label(s, head, x + 53, 420, 255, color);
    s.addImage({ path: icon, x: P(x + 718), y: P(396), w: P(106), h: P(104) });
    items.forEach((t, i) => {
      const y = 532 + i * 120;
      numCircle(s, x + 53, y, `0${i + 1}`);
      tb(s, t, { x: P(x + 165), y: P(y - 2), w: P(680), h: P(84), fontSize: 18, valign: 'middle' });
    });
  };
  col(112, 'Objectives', C.navy, 'img/ic_target.png', [
    'Build a system that reads kepatihan notation from images and outputs text, CSV and MIDI.',
    'Create training data with no manual labelling, using the text stored in gamelanbvg PDFs.',
    'Measure accuracy on real photos and compare it with ChatGPT.',
    'Build a handwritten kepatihan test set and measure how far the model drops on it.',
  ]);
  col(1018, 'Benefits', C.orange, 'img/ic_books.png', [
    'Notation that exists only on paper or in photos can be digitised without retyping.',
    'Musicians and karawitan students can hear the balungan from a photo of a page.',
    'The real-photo test set and code can be reused by later research.',
    'A documented, reproducible basis for governing digital cultural archives.',
  ]);
}

// 6 unchanged
pageImg(6);

// 7 POSITIONING (updated "This work" cell)
{
  const s = pageImg(7);
  rect(s, 1215, 768, 672, 259, C.orange);
  tb(s, [{ text: 'This work', options: { fontFace: HEAD, bold: true, fontSize: 26, breakLine: true } },
         { text: 'To our knowledge, the first to read kepatihan from photos, and the first handwritten kepatihan test set (7 writers).', options: { fontSize: 16 } }],
     { x: P(1267), y: P(805), w: P(590), h: P(200), color: 'FFFFFF', valign: 'middle' });
}

// 8 DATASET (added handwritten data source)
{
  const s = pageImg(8);
  rect(s, 1370, 912, 500, 108, C.panel);
  tb(s, [{ text: '21 handwritten pages', options: { bold: true, color: C.ink, breakLine: true } }, { text: '7 writers copied 3 test songs each by hand. Test only.', options: { color: C.muted } }],
     { x: P(1380), y: P(918), w: P(490), h: P(100), fontSize: 16 });
}

// 9-19 unchanged
for (let n = 9; n <= 19; n++) pageImg(n);

// 20 NEW: HANDWRITTEN TEST SET
{
  const s = native(20, 'Handwritten Test Set', 'New data  ·  7 writers copied test songs by hand');
  rect(s, 112, 368, 1133, 659, C.panel);
  imgFit(s, 'img/hw_w4p2.jpg', 1065, 768, 140, 395, 520, 560);
  imgFit(s, 'img/hw_w2p2.jpg', 1600, 1067, 690, 395, 530, 560);
  tb(s, 'Writer 4, page 2 (left) and writer 2, page 2 (right). Black pen on plain paper, written freehand.', { x: P(140), y: P(960), w: P(1080), h: P(50), fontSize: 13, italic: true, color: C.muted });
  const st = [['21', 'handwritten pages'], ['7', 'writers, 3 pages each'], ['1,590', 'notes to read'], ['0', 'used for training']];
  st.forEach(([n, l], i) => {
    const x = 1282 + (i % 2) * 307, y = 368 + Math.floor(i / 2) * 175;
    rect(s, x, y, 290, 158, C.panel);
    tb(s, n, { x: P(x + 35), y: P(y + 18), w: P(240), h: P(70), fontFace: HEAD, bold: true, fontSize: 34, color: i === 3 ? C.orange : C.ink, valign: 'middle' });
    tb(s, l, { x: P(x + 35), y: P(y + 92), w: P(240), h: P(50), fontSize: 14, color: C.muted });
  });
  rect(s, 1282, 718, 605, 309, C.panel);
  tb(s, [
    { text: 'Songs: ', options: { bold: true } }, { text: '21 of the 43 test songs, never seen in training.', options: { breakLine: true } },
    { text: 'Truth: ', options: { bold: true } }, { text: 'the note sequence from each song’s source PDF, so no manual labels.', options: { breakLine: true } },
    { text: 'Writers: ', options: { bold: true } }, { text: 'informatics students, not gamelan musicians.', options: {} },
  ], { x: P(1317), y: P(745), w: P(545), h: P(260), fontSize: 15, paraSpaceAfter: 8, valign: 'middle' });
}

// 21 NEW: RESULT 5, HANDWRITING
{
  const s = native(21, 'Handwritten Photos', 'Result 5  ·  Same model, same 21 songs: 0.8% wrong on print, 47.0% on handwriting');
  rect(s, 112, 368, 1133, 659, C.panel);
  imgFit(s, 'img/chart_hw_gap.png', 2265, 1317, 125, 375, 1107, 645);
  const cards = [
    ['47.0%', 'notes wrong on handwriting (median 42.9%), vs 0.8% on printed photos of the same songs'],
    ['73%', 'of digits found even when reading order is ignored, so the symbols themselves are misread'],
    ['0.43 / 0.68 / 0.61', 'F1 for gong / kenong / kempul (printed photos: 0.98 / 0.997 / 1.00)'],
  ];
  cards.forEach(([n, l], i) => {
    const y = 368 + i * 225;
    rect(s, 1282, y, 605, 208, C.panel);
    tb(s, n, { x: P(1317), y: P(y + 20), w: P(560), h: P(75), fontFace: HEAD, bold: true, fontSize: i === 2 ? 28 : 36, color: i === 0 ? C.orange : C.ink, valign: 'middle' });
    tb(s, l, { x: P(1317), y: P(y + 100), w: P(545), h: P(95), fontSize: 14, color: C.muted });
  });
}

// 22 NEW: WHY HANDWRITING FAILS
{
  const s = native(22, 'Why Handwriting Fails', 'Error analysis on 21 handwritten pages');
  rect(s, 112, 368, 1033, 659, C.panel);
  imgFit(s, 'img/hw_fail_W4P1.jpg', 1610, 680, 135, 395, 987, 440);
  tb(s, 'Writer 4, page 1, with the boxes the model drew. Many handwritten 2, 5 and 7 get no box at all.', { x: P(140), y: P(850), w: P(980), h: P(60), fontSize: 13, italic: true, color: C.muted });
  tb(s, [{ text: 'Per writer: ', options: { bold: true, color: C.ink } }, { text: '38.4% (best) to 55.0% (worst) notes wrong. Every writer fails, not just one messy hand.', options: { color: C.muted } }],
     { x: P(140), y: P(925), w: P(980), h: P(80), fontSize: 14 });
  const R = [
    ['Unfamiliar shapes', 'Handwritten digits differ from the Balungan font, so many are never detected.'],
    ['Dots and marks', '9.8% of octaves wrong; hand-drawn gong circles are often missed (gong F1 0.43).'],
    ['Not resolution', 'Full-resolution photos (writers 2 and 5) fail as badly as compressed ones.'],
    ['Data caveats', '8 photos were first paired with the wrong song; now fixed. One writer changed the gatra layout.'],
  ];
  R.forEach(([h, d], i) => {
    const y = 368 + i * 168;
    rect(s, 1182, y, 705, 152, C.panel);
    numCircle(s, 1212, y + 37, `0${i + 1}`);
    tb(s, [{ text: h, options: { bold: true, color: C.ink, breakLine: true } }, { text: d, options: { color: C.muted } }], { x: P(1320), y: P(y + 14), w: P(545), h: P(126), fontSize: 15, valign: 'middle' });
  });
}

// 23 NEW: RESULT 6, CHATGPT ON HANDWRITING (numbers from results/compare_summary.md, corrected photo-song list)
{
  const s = native(23, 'Versus ChatGPT on Handwriting', 'Result 6  ·  Same 21 photos: ChatGPT median 1.6% notes wrong, ours 42.9%');
  rect(s, 112, 368, 1133, 659, C.panel);
  imgFit(s, 'img/chart_hw_vs_chatgpt.png', 2265, 1317, 125, 375, 1107, 645);
  tb(s, 'All 21 photos. Same prompt and scoring as the printed test, one new chat per photo. Missing navy bars are near 0%.', { x: P(112), y: P(1040), w: P(1133), h: P(55), fontSize: 13, italic: true, color: C.muted });
  const cards = [
    ['15 of 21', 'photos where ChatGPT made fewer errors than our model (ours better on 6)'],
    ['27.9% vs 47.0%', 'mean notes wrong. Sign test p = 0.078; the 95% bootstrap interval of the gap (−37.6 to 2.4) contains 0, so not significant'],
    ['4 sampak pages', 'ChatGPT writes each lone kenong arc as an extra rest: 98% to 135% wrong there. Without those rests its mean is 10.3%'],
  ];
  cards.forEach(([n, l], i) => {
    const y = 368 + i * 225;
    rect(s, 1282, y, 605, 208, C.panel);
    tb(s, n, { x: P(1317), y: P(y + 20), w: P(560), h: P(75), fontFace: HEAD, bold: true, fontSize: i === 0 ? 36 : 28, color: i === 0 ? C.navy : C.ink, valign: 'middle' });
    tb(s, l, { x: P(1317), y: P(y + 100), w: P(545), h: P(95), fontSize: 14, color: C.muted });
  });
}

// 24 NEW: RESULT 7, FINE-TUNED ON SYNTHETIC HANDWRITING (Kaggle run 26 Oct; scored in one run with orientation from the printed-only model)
{
  const s = native(24, 'Fine-tuning on Synthetic Handwriting', 'Result 7  ·  Preliminary: synthetic handwriting cuts notes wrong from 47.4% to 27.3%');
  rect(s, 112, 368, 1133, 659, C.panel);
  imgFit(s, 'img/chart_hw_finetune.png', 2265, 1317, 125, 375, 1107, 645);
  tb(s, 'None of the 21 photos was used in training. All three systems scored with the same code; both models read in one run (printed-only model: 47.4% here, 47.0% in Result 5, run-to-run variation).', { x: P(112), y: P(1035), w: P(1133), h: P(75), fontSize: 13, italic: true, color: C.muted });
  const cards = [
    ['47.4% → 27.3%', 'mean notes wrong; better on 17 of 21 photos (sign test p = 0.007, 95% interval of the gain 11.5 to 28.0 points)'],
    ['1.4% / 2.5%', 'notes wrong on the 43 printed test songs, clean / degraded (printed-only model: 1.6% / 1.5%)'],
    ['Preliminary', 'Page orientation is set by the printed-only model, a rule chosen after seeing these test photos'],
  ];
  cards.forEach(([n, l], i) => {
    const y = 368 + i * 225;
    rect(s, 1282, y, 605, 208, C.panel);
    tb(s, n, { x: P(1317), y: P(y + 20), w: P(560), h: P(75), fontFace: HEAD, bold: true, fontSize: i === 0 ? 34 : 28, color: i === 0 ? C.orange : C.ink, valign: 'middle' });
    tb(s, l, { x: P(1317), y: P(y + 100), w: P(545), h: P(95), fontSize: 14, color: C.muted });
  });
}

// 25 INTERIM CONCLUSION (updated subtitle, cards 03 and 04)
{
  const s = pageImg(20); renumber(s, 25);
  rect(s, 682, 278, 1205, 100, C.bg);
  tb(s, 'Free labels from PDF text are enough for printed notation, but not yet for handwriting', { x: P(682), y: P(280), w: P(1200), h: P(95), fontSize: 24, color: C.sub, valign: 'middle' });
  rect(s, 726, 893, 530, 125, C.panel);
  tb(s, 'On handwriting from 7 writers: 47.0% of notes wrong (0.8% on print). ChatGPT: median 1.6%.', { x: P(728), y: P(895), w: P(520), h: P(120), fontSize: 16, valign: 'top' });
  rect(s, 1343, 893, 530, 125, C.orange);
  tb(s, 'Synthetic handwriting cut errors to 27.3% (preliminary), but ChatGPT still wins on most pages.',{ x: P(1345), y: P(895), w: P(520), h: P(120), fontSize: 16, bold: true, color: 'FFFFFF', valign: 'top' });
}

// 26 NEXT STEPS (rebuilt)
{
  const s = native(26, 'Next Steps', 'Plan for next week');
  s.addImage({ path: 'img/strip.png', x: P(1030), y: P(175), w: P(835), h: P(95) });
  const steps = [
    ['01', 'Confirm on new writers', C.orange, 'img/ic_font.png', 'Test the fine-tuned model on pages from writers it has never seen, and build the orientation rule into the reader.', 'Validation'],
    ['02', 'Fine-tune', C.navy, 'img/ic_camera.png', 'Correct the boxes for writers 1 to 4, fine-tune, then test only on writers 5 to 7.', 'Data and training'],
    ['03', 'Fix page geometry', C.navy, 'img/ic_crop.png', 'Detect the paper edge, level the page more safely and handle two-column pages: the cause of the 8 failed unseen photos.', 'Robustness'],
    ['04', 'Paper writing', C.orange, 'img/ic_pen.png', 'Final tables and error analysis. The cross-font test moves to future work.', 'Writing'],
  ];
  steps.forEach(([n, h, col, icon, d, cat], i) => {
    const x = 112 + i * 451.5;
    if (icon) s.addImage({ path: icon, x: P(x + 150), y: P(405), w: P(120), h: P(118) });
    else {
      s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: P(x + 160), y: P(420), w: P(100), h: P(72), rectRadius: P(14), fill: { color: C.light }, line: { color: C.ink, width: 3.5 } });
      s.addShape(pres.shapes.RIGHT_TRIANGLE, { x: P(x + 178), y: P(489), w: P(22), h: P(22), fill: { color: C.ink }, line: { type: 'none' } });
      [0, 1, 2].forEach((k) => s.addShape(pres.shapes.OVAL, { x: P(x + 183 + k * 22), y: P(448), w: P(12), h: P(12), fill: { color: C.ink }, line: { type: 'none' } }));
    }
    pill(s, x, 578, 421, n, h, col);
    rect(s, x, 705, 421, 322, C.panel);
    tb(s, d, { x: P(x + 45), y: P(735), w: P(345), h: P(200), fontSize: 16 });
    tb(s, cat, { x: P(x + 45), y: P(965), w: P(345), h: P(45), fontSize: 16, italic: true, color: C.muted });
  });
}

// 27-29 references and closing
renumber(pageImg(22), 27); renumber(pageImg(23), 28); pageImg(24);

pres.writeFile({ fileName: OUT }).then(() => console.log('written', OUT));
