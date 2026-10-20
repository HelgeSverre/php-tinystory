<?php

declare(strict_types=1);

namespace TinyStory\Training;

use Generator;
use InvalidArgumentException;
use RuntimeException;
use TinyStory\Data\Tokenizer;
use TinyStory\Model\Decoder;

final readonly class Sampler
{
    public function __construct(public Decoder $model, public Tokenizer $tokenizer) {}

    /** @return Generator<int, string> New text only; no hidden resampling or rejection. */
    public function generate(string $prompt, int $maximum = 128, float $temperature = 0.8, int $topK = 40, int $seed = 42): Generator
    {
        if ($maximum < 1 || ! is_finite($temperature) || $temperature < 0 || $topK < 1) {
            throw new InvalidArgumentException('Invalid generation settings.');
        }
        $random = new Random($seed);
        $tokens = [Tokenizer::BOS, ...$this->tokenizer->encode($prompt)];
        for ($step = 0; $step < $maximum; $step++) {
            $context = array_slice($tokens, -$this->model->config->context);
            $pass = $this->model->forward($context, 1, count($context), training: false);
            $vocabulary = $this->model->config->vocabulary;
            $offset = (count($context) - 1) * $vocabulary;
            $logits = [];
            // Only the final vocabulary row crosses back to PHP, never the whole sequence.
            for ($id = 0; $id < $vocabulary; $id++) {
                if ($id !== Tokenizer::BOS) {
                    $logits[$id] = (float) $pass->logits->buffer[$offset + $id];
                }
            }
            arsort($logits, SORT_NUMERIC);
            $logits = array_slice($logits, 0, $topK, preserve_keys: true);
            $maximumLogit = array_first($logits);
            if (! is_finite($maximumLogit)) {
                throw new RuntimeException('Cannot sample non-finite logits.');
            }
            if ($temperature === 0.0) {
                $selected = array_key_first($logits);
            } else {
                $probabilities = array_map(static fn (float $logit): float => exp(($logit - $maximumLogit) / $temperature), $logits);
                $draw = $random->uniform() * array_sum($probabilities);
                $selected = array_key_last($probabilities);
                foreach ($probabilities as $id => $probability) {
                    $draw -= $probability;
                    if ($draw <= 0) {
                        $selected = $id;
                        break;
                    }
                }
            }
            if ($selected === Tokenizer::EOS) {
                return;
            }
            $tokens[] = $selected;
            yield $this->tokenizer->decode([$selected]);
        }
    }
}
