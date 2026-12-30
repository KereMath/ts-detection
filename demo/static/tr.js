"use strict";
/* The Turkish words of the page. The Turkish page loads this file before app.js; whatever is not here, app.js says in
   English. A word that depends on numbers or names is a function of them. Those functions use helpers of app.js
   (whole, number, fixed, listed, NAMES, ORDER), which are there by the time a word is asked for. */
(function () {
  const W = (value) => whole.format(value);
  const N = (value, digits) => number(value, digits);
  const F = (value, digits) => fixed(value, digits);
  const L = (parts) => listed(parts.map(String));
  const low = (name) => (NAMES[name] || name).toLocaleLowerCase("tr-TR");
  const capital = (text) => text.charAt(0).toLocaleUpperCase("tr-TR") + text.slice(1);
  /* what a series carries, as it is said in a sentence: "12 adımlık mevsimsel dönem", "1 ortalama kayması" */
  const carried = (counts, periods) => (periods.length ? [L(periods) + " adımlık mevsimsel dönem"] : [])
    .concat(ORDER.filter((name) => counts[name]).map((name) => counts[name] + " " + low(name)));
  const points = (text) => text.replace(/,/g, ".");          // 10,000 as the server writes it -> 10.000

  window.TEXTS = {
    "names": {
      point_anomaly: "Nokta anomalisi", collective_anomaly: "Kolektif anomali", mean_shift: "Ortalama kayması",
      variance_shift: "Varyans kayması", trend_shift: "Trend kayması", contextual_anomaly: "Bağlamsal anomali",
      stationary: "Durağan", deterministic_trend: "Deterministik trend", stochastic_trend: "Stokastik trend",
      volatility: "Volatilite",
    },
    "sources": { unet: "U-Net bölütleme ağı", cnn_bilstm: "CNN–BiLSTM modelleri" },
    "readings": {
      comma: "Virgüller ondalık virgül olarak okundu.",
      "comma and points": "Virgüller ondalık virgül, noktalar binlik ayırıcı olarak okundu: 1.234,5 sayısı 1234,5 demek.",
      thousands: "Virgüller binlik ayırıcı olarak okundu: 1,234.5 sayısı 1234,5 demek.",
    },
    "kinds": "CSV, TXT, XLSX, XLS, Parquet ya da NPZ kullanın.",
    "and": " ve ",

    /* the series that was entered */
    "column.n": (n) => "sütun " + n,
    "not.numbers": (count, sample) => count + " giriş sayı değil, örneğin “" + sample + "”.",
    "series.range": (count, low, high) => "Seride " + W(count) + " değer var; bu sayfa " + low + " ile " + W(high) + " arası değer kabul ediyor.",
    "no.values": "Henüz değer yok.",
    "values.range": (count, low, high) => W(count) + " değer, " + N(low) + " ile " + N(high) + " arasında.",
    "skip": (one, fits) => (one ? "Onu atla" : "Onları atla") + (fits ? " ve analiz et" : ""),
    "skipped.note": (count) => "Sayı olmayan " + count + " giriş atlandı; zaman adımları kalan değerleri sayıyor.",
    "too.many": (count, over) => W(count) + " değer: bu sayfanın aldığından " + W(over) + " fazla.",
    "first.n": (n) => "İlk " + W(n) + " değeri analiz et",
    "first.note": (n, count) => "Bunlar " + W(count) + " değerin ilk " + W(n) + " tanesi.",
    "last.n": (n) => "Son " + W(n) + " değeri analiz et",
    "last.note": (n, count) => "Bunlar " + W(count) + " değerin son " + W(n) + " tanesi; 0. zaman adımı bunların ilki.",
    "too.few": (count, low) => count + " değer: bu sayfa en az " + low + " değer istiyor.",

    /* examples and files */
    "series.name": (base, events, periods) => {
      const parts = (periods.length ? ["mevsimsellik"] : []).concat(ORDER.filter((name) => events.includes(name)).map(low));
      if (base !== "stationary") parts.unshift(low(base));
      return capital((parts.length ? parts : ["durağan"]).join(" + "));
    },
    "stationary.base": "durağan taban",
    "no.event.no.cycle": "olay yok, mevsimsellik yok",
    "cycle.of": (periods) => L(periods) + " adımlık dönem",
    "n.points": (n) => W(n) + " nokta",
    "example.title": (n) => "Örnek " + n + ": serinin gerçek etiketleri",
    "loading.example": "Örnek yükleniyor…",
    "example.failed": "Örnek yüklenemedi.",
    "cells.skipped": (count) => "Sayı olmayan " + count + " hücre atlandı.",
    "file.large": "Dosya 5 MB'tan büyük.",
    "reading.file": "Dosya okunuyor…",
    "file.failed.status": (status) => "Dosya okunamadı (" + status + ").",
    "first.columns": (n) => "Yalnız ilk " + n + " sayı sütunu sunuluyor.",
    "not.text": "Bu bir metin dosyası değil.",
    "file.failed": "Dosya okunamadı.",

    /* the wait */
    "wait.line": "Sırada bekliyor",
    "wait.ahead": (n) => "Sizinkinden önce " + n + " seri var",
    "wait.next": "Sıradaki sizinki",
    "wait.networks": "Ağlar yükleniyor",
    "part.of": (a, b) => " " + a + " / " + b,
    "stage.seasonality": "Mevsimsellik adımı",
    "stage.gate": "Durağanlık kapısı",
    "stage.models": "CNN–BiLSTM modeli",
    "stage.contextual": "Bağlamsal anomaliler",
    "step.of": (at, count, name) => "Adım " + at + " / " + count + ": " + name,
    "wait.cycle": "Tekrarlayan bir dönem aranıyor; sürenin çoğu burada geçer",
    "wait.long": "Güçlü mevsimselliği olan uzun bir seri bir dakika sürebilir; Durdur ile kesilir",
    "see.notice": "Yapılabilecekler serinin altında.",
    "analyzing": "Analiz ediliyor",
    "long.wait": "Uzun bir seri çoğunlukla 5–30 saniye sürer; güçlü mevsimselliği olan bir seri bir dakika sürebilir.",
    "analyzing.n": (n) => W(n) + " nokta analiz ediliyor",
    "usually": "Çoğunlukla 5–30 saniye",
    "seconds.short": " sn",
    "request.failed.status": (status) => "İstek başarısız oldu (" + status + ").",
    "kept.answer": (seconds) => "Bu örnek daha önce " + N(seconds, 1) + " saniyede analiz edildi; cevabı saklanmıştı.",
    "done.in": (seconds) => N(seconds, 1) + " saniyede bitti.",
    "stopped": "Durduruldu: seri analiz edilmedi.",
    "request.failed": "İstek başarısız oldu.",
    "analyze": "Analiz et",

    /* the answer against the label of an example */
    "diff.base": (label, found, gate) => "Taban tipi: etiket " + low(label) + " diyor, dedektör " + low(found) + " diyor" + (gate ? " (kapı belirledi)" : "") + ".",
    "diff.missed": (names) => "Etikette var ama bulunmadı: " + L(names.map(low)) + ".",
    "diff.extra": (names, counts) => "Bulundu ama etikette yok: " + L(names.map((name) => counts[name] + " " + low(name))) + ".",
    "diff.cycle.off": (periods) => "Etikette " + L(periods) + " adımlık mevsimsel dönem var; mevsimsellik adımı kapalı olduğu için aranmadı.",
    "diff.cycle.lost": (periods) => "Etikette olup bulunmayan mevsimsel dönem: " + L(periods) + " adım.",
    "diff.cycle.added": (periods) => "Bulunan ama etikette olmayan mevsimsel dönem: " + L(periods) + " adım.",
    "differs": "Dedektör farklı diyor",
    "agrees": "Dedektör aynı fikirde",
    "same.as.label": "Taban tipi, olay tipleri ve mevsimsel dönem etiketle aynı.",

    /* the result */
    "why.gate": (score, limit) => "Durağanlık kapısının skoru " + N(score, 2) + "; " + N(limit, 2) + " olan eşiğinde ya da üstünde.",
    "why.stationary": "Taban tipi durağan; olay yok, mevsimsel dönem yok.",
    "why.carries": (counts, periods) => "Taban tipi durağan, ama seride " + L(carried(counts, periods)) + " var. Böyle bir seri tabanıyla değil, içindekiyle adlandırılır.",
    "why.base": (base, counts, periods) => {
      const parts = carried(counts, periods);
      return "Taban tipi " + low(base) + (parts.length ? "; seride " + L(parts) + " var" : "") + ".";
    },
    "none.gate": "Bildirilmedi: kapı cevapladı",
    "none.found": "Bulunmadı",
    "every.steps": (periods) => L(periods) + " adımda bir",
    "cycle.off": "Aranmadı: mevsimsellik adımı kapalı",
    "base.note.gate": "Durağanlık kapısı belirledi. Çubuklar U-Net'lerin verdiği olasılıklar.",
    "base.note": "U-Net'lerin verdiği olasılıklar.",
    "off": "Kapalı",
    "cycle.out": (periods) => L(periods) + " adımlık dönem çıkarıldı",
    "no.cycle": "Mevsimsellik bulunmadı",
    "gate.fired": (score, limit) => "Skor " + F(score, 2) + "; " + N(limit, 2) + " eşiğinde ya da üstünde: durağan, olay yok",
    "gate.passed": (score, limit) => "Skor " + F(score, 2) + "; " + N(limit, 2) + " eşiğinin altında: ağlar karar veriyor",
    "base.gate": "Durağan, kapı belirledi",
    "n.of": (count, name) => count + " " + low(name),
    "events.gate": "Bildirilmedi: kapı cevapladı",
    "no.event": "Olay bulunmadı",
    "chart.sub": (n, periods) => W(n) + " nokta. Gölgeli aralıklar bulunan olaylar."
      + (periods.length ? " " + L(periods) + " adımlık mevsimsel dönem bulundu ve ağlar seriyi okumadan önce çıkarıldı." : ""),
    "chart.note": (source) => "Her panel bir olay tipi: her zaman adımındaki skoru, 0 ile 1 arasında; skorları " + source + " veriyor."
      + " Kesikli çizgi, bir skorun olay sayılması için ulaşması gereken eşik. Skoru eşiğinin yarısının altında kalan panel tek satıra katlanır; grafiğin üstündeki adlar panelleri açar ve katlar."
      + " Bir zaman adımındaki değeri ve bütün skorları okumak için imleci grafiğin üzerinde gezdirin ya da grafiğe odaklanıp ok tuşlarını kullanın."
      + " Yakından bakmak için grafikte sürükleyin, iki parmakla açın ya da Ctrl'yi basılı tutup tekerleği çevirin; çift tıklama ya da 0 tuşu bütün seriyi geri getirir."
      + " Grafiğin üstündeki şerit serinin tamamı: üzerindeki çerçeve gösterilen kısımdır ve sürüklenebilir.",
    "chart.label": (n) => "Serinin çizgi grafiği; " + n + " olay bulundu. Olaylar aşağıdaki tabloda.",
    "table.note": "Zaman adımları 0'dan başlar. Başlangıç ve bitiş olayı sınırlar; bitiş olaya dahil değildir. Olayı grafikte görmek için bir satır seçin; seri uzunsa grafik oraya yaklaşır.",
    "table.empty": "Listelenecek olay yok.",

    /* the chart */
    "range.shown": (a, b, count, n) => "Zaman adımları " + W(a) + "–" + W(b) + " (" + W(n) + " noktanın " + W(count) + " tanesi)",
    "hint.pinch": "Yakından bakmak için grafiği iki parmakla açın ya da şeridin bir ucunu sürükleyin.",
    "hint.drag": "Yakından bakmak için grafikte sürükleyin ya da şeridin bir ucunu sürükleyin.",
    "open.all": "Hepsini aç",
    "fold.quiet": "Sessiz olanları katla",
    "axis.time": "zaman adımı",
    "threshold.at": (value) => "eşik " + F(value, 2),
    "no.threshold": "sabit eşik yok",
    "folded.short": "Katlanmış paneller. Açmak için bir satır seçin.",
    "folded.long": "Katlanmış paneller: skor eşiğin yarısının altında kalıyor. Açmak için bir satır seçin.",
    "peak": (value, at, limit) => "en yüksek skor " + F(value, 2) + ", adım " + W(at) + (limit === null ? "" : " · eşik " + F(limit, 2)),
    "time.step": (i) => "Zaman adımı " + W(i),
    "value": "değer",
    "tip.event": " · olay",
    "tip.event.at": (a, b) => " · olay " + W(a) + "–" + W(b),
    "release": (a, b) => "Bırakınca " + W(a) + "–" + W(b) + " zaman adımları gösterilir.",
    "close": "Kapat",
    "full.screen": "Tam ekran",

    /* the link, the picture, the code, the buttons */
    "copied": "Kopyalandı",
    "in.address.bar": "Adres çubuğunda",
    "share.link": "Bağlantıyı paylaş",
    "copy.link": "Bağlantıyı kopyala",
    "picture.range": (span, n, after) => (span ? "zaman adımları " + W(span[0]) + "–" + W(span[1]) + " / " : "") + W(n) + " nokta" + (after ? ", mevsimsellik adımından sonra" : ""),
    "picture.foot": (version, source, limit, season) => "ts-detection" + (version ? " " + version : "") + " · olaylar: " + source + " · "
      + (limit === null ? "kapı kapalı" : "kapı eşiği " + N(limit, 2)) + (season ? "" : " · mevsimsellik adımı kapalı"),
    "code.comment": "seriniz, her satırda bir değer",
    "selected": "Seçildi",
    "copy": "Kopyala",
    "what.these.do": "Bunlar ne yapar",
    "show.less": "Daha az göster",
    "limits": (low, high) => low + " ile " + W(high) + " arası",

    /* the rating */
    "rate.star": (k, word) => "5 üzerinden " + k + ": " + word,
    "rate.saving": "Kaydediliyor…",
    "rate.failed": (status) => "İstek başarısız oldu (" + status + ").",
    "rate.saved": "Kaydedildi. Teşekkürler.",
    "rate.sent.series": "Serinizle birlikte gönderildi. Teşekkürler.",
    "rate.sent": "Gönderildi. Teşekkürler.",
    "rate.lost": (why) => "Puan kaydedilemedi. " + why,
    "rate.result.1": "Yanlış",
    "rate.result.2": "Çoğu yanlış",
    "rate.result.3": "Kısmen doğru",
    "rate.result.4": "Çoğu doğru",
    "rate.result.5": "Doğru",
    "rate.site.1": "Kötü",
    "rate.site.2": "Zayıf",
    "rate.site.3": "İdare eder",
    "rate.site.4": "İyi",
    "rate.site.5": "Çok iyi",

    /* What the server says when it refuses something. It speaks English; the page says the same in Turkish. A message
       that no line here matches is shown as it came. */
    "server": [
      [/^The demo is busy\. Try again in a moment\.$/, "Demo şu an meşgul. Biraz sonra yeniden deneyin."],
      [/^Too many requests\. Wait a minute and try again\.$/, "Çok fazla istek geldi. Bir dakika bekleyip yeniden deneyin."],
      [/^The series has ([\d,]+) values; this page accepts (\d+) to ([\d,]+)\.$/, (m) => "Seride " + points(m[1]) + " değer var; bu sayfa " + m[2] + " ile " + points(m[3]) + " arası değer kabul ediyor."],
      [/^The series holds missing or infinite values; fill or remove them first\.$/, "Seride eksik ya da sonsuz değerler var; önce bunları doldurun ya da çıkarın."],
      [/^Every value of the series is the same\.$/, "Serinin bütün değerleri aynı."],
      [/^The analysis was stopped\.$/, "Analiz durduruldu."],
      [/^There is no such example\.$/, "Böyle bir örnek yok."],
      [/^This kind of file is not read here\. Use CSV, TXT, XLSX, XLS, Parquet or NPZ\.$/, "Bu tür dosya burada okunmuyor. CSV, TXT, XLSX, XLS, Parquet ya da NPZ kullanın."],
      [/^The file is larger than 5 MB\.$/, "Dosya 5 MB'tan büyük."],
      [/^The file is empty\.$/, "Dosya boş."],
      [/^The file took too long to read\.$/, "Dosyanın okunması çok uzun sürdü."],
      [/^The file could not be read\.$/, "Dosya okunamadı."],
      [/^The file is damaged or is not what its name says\.$/, "Dosya bozuk ya da adının söylediği türde değil."],
      [/^The file is too large when unpacked\.$/, "Dosya açılınca çok büyük."],
      [/^The file has more than ([\d,]+) rows; this page accepts series of (\d+) to ([\d,]+) values\.$/, (m) => "Dosyada " + points(m[1]) + " satırdan fazlası var; bu sayfa " + m[2] + " ile " + points(m[3]) + " arası değerli serileri kabul ediyor."],
      [/^The file has ([\d,]+) rows; this page accepts series of (\d+) to ([\d,]+) values\.$/, (m) => "Dosyada " + points(m[1]) + " satır var; bu sayfa " + m[2] + " ile " + points(m[3]) + " arası değerli serileri kabul ediyor."],
      [/^No column of numbers was found in the file\.$/, "Dosyada sayı sütunu bulunamadı."],
      [/^The first sheet of the workbook is empty\.$/, "Çalışma kitabının ilk sayfası boş."],
      [/^Sheet “(.*)”, the first of (\d+) sheets\.$/, (m) => "Sayfa “" + m[1] + "”, " + m[2] + " sayfanın ilki."],
      [/^Sheet “(.*)”\.$/, (m) => "Sayfa “" + m[1] + "”."],
      [/^Reading (.+) needs the (.+) package on the server\.$/, (m) => "Bu dosyayı okumak için sunucuda " + m[2] + " paketi gerekiyor."],
      [/^The file is too large to read\.$/, "Dosya okunamayacak kadar büyük."],
      [/^The file could not be read as (.+)\.$/, "Dosya, adının söylediği türde okunamadı."],
      [/^Ratings are not kept here\.$/, "Burada puan saklanmıyor."],
      [/^A rating needs at least one mark\.$/, "Bir puan için en az bir yıldız gerekir."],
      [/^The rating names an event type that does not exist\.$/, "Puanda var olmayan bir olay tipi geçiyor."],
      [/^The series cannot be stored as it is\.$/, "Seri bu hâliyle saklanamıyor."],
      [/^There are enough ratings for today\. Thank you\.$/, "Bugünlük yeterince puan toplandı. Teşekkürler."],
      [/^The rating could not be saved\. Try again in a moment\.$/, "Puan kaydedilemedi. Biraz sonra yeniden deneyin."],
    ],
  };
})();
