<?php

declare(strict_types=1);

namespace TinyStory\Training;

use Generator;
use InvalidArgumentException;
use RuntimeException;
use TinyStory\Data\Tokenizer;
use TinyStory\Model\Decoder;
use TinyStory\Model\Inference;

final readonly class Sampler
{
    public function __construct(public Decoder $model, public Tokenizer $tokenizer, public bool $cached = true) {}

    /** @return Generator<int, string> New text only; no hidden resampling or rejection. */
    public function generate(string $prompt, int $maximum = 128, float $temperature = 0.8, int $topK = 40, int $seed = 42): Generator
    {
        if ($maximum < 1 || ! is_finite($temperature) || $temperature < 0 || $topK < 1) {
            throw new InvalidArgumentException('Invalid generation settings.');
        }
        $random = new Random($seed);
        $tokens = [Tokenizer::BOS, ...$this->tokenizer->encode($prompt)];
        $inference = $this->cached ? new Inference($this->model) : null;
        if ($inference !== null) {
            foreach (array_slice($tokens, -$this->model->config->context) as $token) {
                $lastLogits = $inference->next($token);
            }
        }
        for ($step = 0; $step < $maximum; $step++) {
            if ($inference === null) {
                $context = array_slice($tokens, -$this->model->config->context);
                $lastLogits = $this->model->forward($context, 1, count($context), training: false)->logits;
            } elseif ($step > 0) {
                $lastLogits = $inference->next(array_last($tokens));
            }
            $vocabulary = $this->model->config->vocabulary;
            $offset = $lastLogits->size - $vocabulary;
            $logits = [];
            // Only the final vocabulary row crosses back to PHP, never the whole sequence.
            for ($id = 0; $id < $vocabulary; $id++) {
                if ($id !== Tokenizer::BOS) {
                    $logits[$id] = (float) $lastLogits->buffer[$offset + $id];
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
