<?php

declare(strict_types=1);

use TinyStory\Data\Tokenizer;
use TinyStory\Model\Decoder;
use TinyStory\Model\Inference;
use TinyStory\Model\ModelConfig;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\Sampler;

it('matches full forward logits before and after sliding the context', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    foreach ([1, 4, 12] as $context) {
        $model = new Decoder(new ModelConfig(vocabulary: 9, context: $context, layers: 2, width: 12, heads: 3, hidden: 20), $b);
        $inference = new Inference($model);
        $tokens = [];
        foreach ([1, 2, 3, 2, 5, 6, 1, 8, 4, 3, 2, 1, 7, 8, 2] as $token) {
            $tokens[] = $token;
            $window = array_slice($tokens, -$context);
            $expected = array_slice($b->values($model->forward($window, 1, count($window), training: false)->logits), -9);
            $actual = $inference->next($token);
            expect($actual->shape)->toBe([1, 9]);
            assertClose($b->values($actual), $expected, $driver === 'native' ? 2e-6 : 1e-12);
        }
    }
})->with('backends');

it('isolates generation sessions and rejects invalid tokens without advancing', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    $model = new Decoder(new ModelConfig(vocabulary: 9, context: 4, layers: 2, width: 8, heads: 2, hidden: 12), $b);
    $first = new Inference($model);
    $second = new Inference($model);
    $one = $first->next(1);
    $other = $second->next(8);
    expect($b->values($one))->not->toBe($b->values($other));
    expect(fn () => $first->next(-1))->toThrow(InvalidArgumentException::class);
    expect(fn () => $first->next(9))->toThrow(InvalidArgumentException::class);
    $expected = array_slice($b->values($model->forward([1, 2], 1, 2, training: false)->logits), -9);
    assertClose($b->values($first->next(2)), $expected, 2e-6);
})->with('backends');

it('preserves seeded and greedy samples with empty short and oversized prompts', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    $tokenizer = Tokenizer::train(['A'], 258);
    foreach ([4, 32] as $context) {
        $model = new Decoder(new ModelConfig(vocabulary: 258, context: $context, layers: 2, width: 8, heads: 2, hidden: 12), $b);
        $cached = new Sampler($model, $tokenizer, cached: true);
        $reference = new Sampler($model, $tokenizer, cached: false);
        foreach (['', 'A', 'A long prompt that fills the context window.'] as $prompt) {
            foreach ([0.0, 0.8] as $temperature) {
                $expected = iterator_to_array($reference->generate($prompt, 20, $temperature, seed: 37));
                expect(iterator_to_array($cached->generate($prompt, 20, $temperature, seed: 37)))->toBe($expected);
            }
        }
    }
})->with('backends');
