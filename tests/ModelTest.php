<?php

declare(strict_types=1);

use TinyStory\Model\Decoder;
use TinyStory\Model\ModelConfig;
use TinyStory\Tensor\BackendKind;
use TinyStory\Training\AdamW;

function tinyConfig(): ModelConfig
{
    return new ModelConfig(vocabulary: 9, context: 4, layers: 2, width: 8, heads: 2, hidden: 12);
}

it('uses PHP 8.5 immutable configuration updates', function () {
    $original = tinyConfig();
    $changed = $original->with(['width' => 12, 'heads' => 3]);
    expect($original->width)->toBe(8)->and($changed->headWidth)->toBe(4);
    expect(fn () => $original->with(['width' => 7]))->toThrow(InvalidArgumentException::class);
});

it('does not let future tokens affect earlier logits', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    $model = new Decoder(tinyConfig(), $b);
    $first = $b->values($model->forward([1, 2, 3, 4], 1, 4, training: false)->logits);
    $second = $b->values($model->forward([1, 2, 7, 8], 1, 4, training: false)->logits);
    assertClose(array_slice($first, 0, 18), array_slice($second, 0, 18), 1e-6);
    expect(array_slice($first, 18))->not->toBe(array_slice($second, 18));
})->with('backends');

it('matches native and reference forward and every parameter gradient', function () {
    $php = new Decoder(tinyConfig(), BackendKind::Php->create());
    $native = new Decoder(tinyConfig(), BackendKind::Native->create());
    $tokens = [1, 2, 1, 4, 3, 2, 5, 1];
    $targets = [2, 1, 4, 5, 2, 5, 1, 6];
    $lossPhp = $php->loss($tokens, $targets, 2, 4, backward: true);
    $lossNative = $native->loss($tokens, $targets, 2, 4, backward: true);
    expect($lossNative)->toEqualWithDelta($lossPhp, 1e-5);
    foreach ($php->parameters as $name => $parameter) {
        assertClose($native->backend->values($native->parameters[$name]->gradient), $php->backend->values($parameter->gradient), 3e-5);
    }
});

it('matches finite differences through all parameter families including tied embeddings', function (string $driver) {
    $b = BackendKind::from($driver)->create();
    $model = new Decoder(tinyConfig(), $b);
    $tokens = [1, 2, 1, 3];
    $targets = [2, 1, 3, 4];
    $model->loss($tokens, $targets, 1, 4, backward: true);
    $epsilon = $driver === 'native' ? 0.001 : 1e-5;
    $tolerance = $driver === 'native' ? 5e-3 : 2e-5;
    foreach ($model->parameters as $parameter) {
        $indices = [0, intdiv($parameter->value->size, 2), $parameter->value->size - 1];
        if ($parameter->name === 'token') {
            // Exercise lookup and output-projection contributions in the same entry.
            // Token 1 occurs twice in the input; token 3 occurs once.
            $indices[] = $model->config->width + 3;
            $indices[] = 3 * $model->config->width + 2;
        }
        foreach (array_unique($indices) as $index) {
            $original = $parameter->value->buffer[$index];
            $analytical = $parameter->gradient->buffer[$index];
            $parameter->value->buffer[$index] = $original + $epsilon;
            $plus = $model->loss($tokens, $targets, 1, 4);
            $parameter->value->buffer[$index] = $original - $epsilon;
            $minus = $model->loss($tokens, $targets, 1, 4);
            $parameter->value->buffer[$index] = $original;
            expect($analytical)->toEqualWithDelta(($plus - $minus) / (2 * $epsilon), $tolerance, "$parameter->name at $index");
        }
    }
})->with('backends');

it('learns a fixed sequence from random weights', function (string $driver) {
    $model = new Decoder(tinyConfig(), BackendKind::from($driver)->create());
    $optimizer = new AdamW($model);
    $tokens = [1, 2, 3, 4];
    $targets = [2, 3, 4, 5];
    $initial = $model->loss($tokens, $targets, 1, 4);
    for ($step = 0; $step < 120; $step++) {
        $model->zeroGradients();
        $model->loss($tokens, $targets, 1, 4, backward: true);
        $optimizer->update(0.02, weightDecay: 0);
    }
    $final = $model->loss($tokens, $targets, 1, 4);
    expect($initial)->toBeGreaterThan(2)->and($final)->toBeLessThan(0.05);
})->with('backends');
