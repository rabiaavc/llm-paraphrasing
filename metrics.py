import nltk
from nltk.tokenize import word_tokenize
from nltk.translate.meteor_score import meteor_score
from sacrebleu.metrics import BLEU, CHRF

nltk.download("wordnet", quiet=True)
nltk.download("punkt_tab", quiet=True)


def compute_meteor(hypotheses, references):
    """Average of sentence-level METEOR scores, on a 0-100 scale."""
    scores = [
        meteor_score([word_tokenize(ref)], word_tokenize(hyp))
        for hyp, ref in zip(hypotheses, references)
    ]
    return 100 * sum(scores) / len(scores)


def compute_metrics(hypotheses, references):
    """Corpus-level BLEU and chrF, plus mean METEOR."""
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length")

    bleu = BLEU()
    chrf = CHRF()
    bleu_score = bleu.corpus_score(hypotheses, [references]).score
    chrf_score = chrf.corpus_score(hypotheses, [references]).score

    return {
        "bleu": bleu_score,
        "meteor": compute_meteor(hypotheses, references),
        "chrf": chrf_score,
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
    }