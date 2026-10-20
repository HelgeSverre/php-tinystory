<?php

declare(strict_types=1);

use TinyStory\Data\Corpus;
use TinyStory\Data\TokenDataset;
use TinyStory\Data\Tokenizer;
use TinyStory\Training\Random;

it('roundtrips unseen unicode whitespace digits and every byte with our BPE', function () {
    $tokenizer = Tokenizer::train(array_fill(0, 12, "The little cat sat. The little dog ran.\nA blue box."), 290);
    expect($tokenizer->size)->toBeGreaterThan(258);
    $loaded = Tokenizer::fromJson($tokenizer->json());
    foreach (['The little dog sat.', "0 0123\n\n\tBergen, blåbær 🐱", implode('', array_map(chr(...), range(0, 255)))] as $text) {
        expect($loaded->decode($loaded->encode($text, boundaries: true)))->toBe($text);
        expect($loaded->encode($text))->toBe($tokenizer->encode($text));
    }
    expect($loaded->hash())->toBe($tokenizer->hash());
});

it('learns deterministic merge ranks and compresses repeated words', function () {
    $stories = array_fill(0, 10, 'banana bandana banana bandana');
    $a = Tokenizer::train($stories, 280);
    $b = Tokenizer::train($stories, 280);
    expect($a->json())->toBe($b->json());
    expect(count($a->encode($stories[0])))->toBeLessThan(strlen($stories[0]) / 2);
});

it('reads story boundaries without mixing documents', function () {
    $path = tempnam(sys_get_temp_dir(), 'tinystory-corpus-');
    try {
        file_put_contents($path, "First story.\n<|endoftext|>\nSecond\nstory.<|endoftext|>Third.");
        expect(iterator_to_array(Corpus::stories($path), preserve_keys: false))->toBe(['First story.', "Second\nstory.", 'Third.']);
        expect(iterator_to_array(Corpus::stories($path, 1), preserve_keys: false))->toBe(['First story.']);
    } finally {
        unlink($path);
    }
});

it('samples shifted targets deterministically from the token file', function () {
    $path = tempnam(sys_get_temp_dir(), 'tinystory-tokens-');
    try {
        file_put_contents($path, pack('v*', ...range(0, 99)));
        $dataset = new TokenDataset($path);
        [$x, $y] = $dataset->batch(new Random(123), 3, 8);
        expect($dataset->batch(new Random(123), 3, 8))->toBe([$x, $y]);
        expect(count($x))->toBe(24);
        foreach ($x as $i => $value) {
            expect($y[$i])->toBe($value + 1);
        }
    } finally {
        unset($dataset);
        unlink($path);
    }
});
