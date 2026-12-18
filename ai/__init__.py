"""TypeBoard ANN package: next-word prediction implemented from scratch.

Quick start
-----------
Train from the bundled corpus::

    from ai import Trainer, load_default_training_config

    trainer = Trainer(load_default_training_config())
    result = trainer.train(save=True)          # writes models/model_weights.txt + model_meta.json
    print(result.metrics)

Load the trained model and predict::

    from ai import load_model_from_dir

    predictor = load_model_from_dir("models", top_k=3)
    for item in predictor.predict("I will"):
        print(item.word, item.probability)
"""

from __future__ import annotations

from .dataset import (
    Dataset,
    DatasetSplit,
    build_examples,
    make_examples,
    prepare_datasets,
    prepare_datasets_from_tokenized,
    read_corpus_text,
    split_dataset,
)
from .metrics import (
    evaluate_model,
    mean_cross_entropy,
    perplexity,
    perplexity_from_loss,
    rank_predictions,
    top1_accuracy,
    top3_accuracy,
    top_k_accuracy,
)
from .neural_network import (
    PARAMETER_ORDER,
    WEIGHTS_TEXT_FORMAT_VERSION,
    FeedForwardANN,
    NeuralLanguageModel,
    NeuralNetwork,
    cross_entropy,
    cross_entropy_from_logits,
    log_softmax,
    relu,
    softmax,
)
from .optimizer import Adam, AdamOptimizer
from .predictor import (
    ARCHITECTURE,
    MODEL_LEGACY_NPZ_NAME,
    MODEL_META_NAME,
    MODEL_NPZ_NAME,
    MODEL_SCHEMA_VERSION,
    MODEL_VERSION,
    MODEL_WEIGHTS_NAME,
    ModelLoadError,
    NextWordPredictor,
    Prediction,
    load_model,
    load_model_from_dir,
    load_predictor,
    save_model,
)
from .tokenizer import (
    BOS_TOKEN,
    DEFAULT_TOKENIZER,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    UNK_TOKEN,
    Tokenizer,
    is_special_token,
    is_word_token,
    normalize_text,
    split_sentences,
    tokenize,
    tokenize_sentences,
)
from .trainer import (
    Trainer,
    TrainingConfig,
    TrainingHistory,
    TrainingResult,
    default_corpus_path,
    default_models_dir,
    load_default_training_config,
)
from .vocabulary import Vocab, Vocabulary

__version__ = "1.0.0"

__all__ = [
    "__version__",
    # tokenizer
    "Tokenizer",
    "DEFAULT_TOKENIZER",
    "PAD_TOKEN",
    "UNK_TOKEN",
    "BOS_TOKEN",
    "SPECIAL_TOKENS",
    "normalize_text",
    "tokenize",
    "split_sentences",
    "tokenize_sentences",
    "is_special_token",
    "is_word_token",
    # vocabulary
    "Vocabulary",
    "Vocab",
    # dataset
    "Dataset",
    "DatasetSplit",
    "build_examples",
    "make_examples",
    "split_dataset",
    "prepare_datasets",
    "prepare_datasets_from_tokenized",
    "read_corpus_text",
    # neural network
    "NeuralLanguageModel",
    "NeuralNetwork",
    "FeedForwardANN",
    "relu",
    "softmax",
    "log_softmax",
    "cross_entropy",
    "cross_entropy_from_logits",
    "WEIGHTS_TEXT_FORMAT_VERSION",
    "PARAMETER_ORDER",
    # optimizer
    "Adam",
    "AdamOptimizer",
    # metrics
    "top_k_accuracy",
    "top1_accuracy",
    "top3_accuracy",
    "mean_cross_entropy",
    "perplexity",
    "perplexity_from_loss",
    "rank_predictions",
    "evaluate_model",
    # trainer
    "Trainer",
    "TrainingConfig",
    "TrainingHistory",
    "TrainingResult",
    "load_default_training_config",
    "default_corpus_path",
    "default_models_dir",
    # predictor / persistence
    "MODEL_SCHEMA_VERSION",
    "MODEL_VERSION",
    "ARCHITECTURE",
    "MODEL_NPZ_NAME",
    "MODEL_WEIGHTS_NAME",
    "MODEL_LEGACY_NPZ_NAME",
    "MODEL_META_NAME",
    "ModelLoadError",
    "Prediction",
    "NextWordPredictor",
    "save_model",
    "load_model",
    "load_model_from_dir",
    "load_predictor",
]
