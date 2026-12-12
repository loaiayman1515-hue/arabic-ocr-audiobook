"""Arabic utilities, page-number removal (audit D1), footnotes (synthetic only) and TTS text prep."""

from arabic_ocr.domain.arabic import normalize_text, skeleton, strip_diacritics, tokenize_with_offsets
from arabic_ocr.domain.footnotes import associate_footnotes, find_refs, parse_footnote_block
from arabic_ocr.domain.page_numbers import infer_offset, remove_page_number
from arabic_ocr.pipelines.audiobook.text_prep import chunk_text, load_lexicon, prepare_tts_text

# --- Arabic -------------------------------------------------------------------------------------


def test_normalization_is_for_matching_only_and_keeps_letters():
    assert normalize_text("بِسْمِ اللَّهِ الرَّحْمَٰنِ ٱلرَّحِيمِ") == "بسم الله الرحمن الرحيم"
    assert strip_diacritics("مُحَمَّدٌ") == "محمد"
    assert normalize_text("ﷺ") == "صلي الله عليه وسلم"  # ligature expanded (ى -> ي is matching-only folding)


def test_tokens_keep_offsets_into_original_text():
    text = "قال: ﴿الْحَمْدُ لِلَّهِ﴾"
    toks = tokenize_with_offsets(text)
    assert [t["norm"] for t in toks] == ["قال", "الحمد", "لله"]
    assert text[toks[1]["start"] : toks[1]["end"]].startswith("﴿الْحَمْدُ")


def test_skeleton_merges_dotted_letters():
    assert skeleton("بيت") == skeleton("نبت")


# --- page numbers (D1) -----------------------------------------------------------------------------


def test_standalone_page_number_line_removed_like_notebook():
    r = remove_page_number("٢٢٨\nذكر إسلام عمر", "", pdf_page=228, offset=None)
    assert r.body == "ذكر إسلام عمر" and r.printed_page_number == 228 and r.removed == ["standalone_top"]


def test_page_number_glued_to_first_line_removed_when_it_matches_expected():
    # Observed on Kaggle: "٢٢٨ ذِكْرُ إِسْلامِ عُمَرَ ..." was narrated as "مئتان و ثمانية و عشرون ذكر ..."
    r = remove_page_number("٢٢٨ ذِكْرُ إِسْلامِ عُمَرَ بنِ الخَطَّاب", "", pdf_page=228, offset=None)
    assert r.body == "ذِكْرُ إِسْلامِ عُمَرَ بنِ الخَطَّاب" and r.printed_page_number == 228
    r2 = remove_page_number("229 قال: فقامت المرأة", "", pdf_page=229, offset=None)
    assert r2.body == "قال: فقامت المرأة"


def test_misread_standalone_number_is_removed_but_not_announced():
    r = remove_page_number("2030\n\nقال: فخرجت", "", pdf_page=230, offset=None)  # tesseract misread of 230
    assert r.body == "قال: فخرجت" and r.printed_page_number is None
    assert r.flags == ["page_number_unexpected:2030"] and r.candidates == [2030]


def test_unexpected_leading_number_is_kept_and_flagged():
    r = remove_page_number("١٥ رجلا خرجوا", "", pdf_page=228, offset=None)
    assert r.body == "١٥ رجلا خرجوا" and r.printed_page_number is None
    assert r.candidates == [15] and r.flags == ["possible_page_number_kept:15"]


def test_hadith_numbers_and_volume_refs_are_never_page_numbers():
    assert remove_page_number("٢٢٨ - حدثنا محمد", "", 228, None).body == "٢٢٨ - حدثنا محمد"
    assert remove_page_number("٢٢٨/٣ قال", "", 228, None).body == "٢٢٨/٣ قال"


def test_offset_is_used_and_bottom_number_removed():
    r = remove_page_number("نص الصفحة", "(١) حاشية\n٢١٢", pdf_page=220, offset=-8)
    assert r.footnotes == "(١) حاشية" and r.printed_page_number == 212
    r = remove_page_number("٢١٢ نص", "", pdf_page=220, offset=-8)
    assert r.body == "نص"


def test_offset_inference_needs_agreement():
    assert infer_offset([(220, 212), (221, 213), (222, 214)], 3) == -8
    assert infer_offset([(220, 212), (221, 15)], 3) is None
    assert infer_offset([(220, 212), (221, 213), (222, 15), (223, 40), (224, 77)], 3) is None  # < 60%


# --- footnotes (synthetic; not validated on real pages) ------------------------------------------------


def test_footnote_parse_and_association():
    cont, notes, looks = parse_footnote_block("(١) رواه البخاري.\n(٢) انظر الطبقات.")
    assert looks and cont == "" and [n["key"] for n in notes] == [1, 2]
    refs = find_refs("قال كذا (١) ثم قال (٢).", [], {1, 2})
    assoc, flags = associate_footnotes(refs, notes, 10)
    assert set(assoc) == {1, 2} and flags == []


def test_reference_without_note_is_flagged_not_placed():
    refs = find_refs("﴿إن كنتم مؤمنين﴾ [٢].", [], set())
    assoc, flags = associate_footnotes(refs, [], 229)
    assert assoc == {} and flags == ["footnote_missing_for_ref:2"]


# --- TTS text preparation ------------------------------------------------------------------------------


def test_tts_text_is_derived_copy():
    src = "رواه البخاري (٤/٢٠٧) ص ١٢ اهـ (١)"
    t, _ = prepare_tts_text(src, load_lexicon(), numbers=True)
    assert "الجزء أربعة" in t and "الصفحة مئتان و سبعة" in t and "صفحة اثنا عشر" in t and "انتهى" in t
    assert "(١)" not in t and src == "رواه البخاري (٤/٢٠٧) ص ١٢ اهـ (١)"


def test_chunking_never_splits_words():
    text = "كلمة " * 120
    chunks = chunk_text(text.strip(), 50)
    assert all(len(c) <= 50 for c in chunks) and " ".join(chunks).split() == text.split()
