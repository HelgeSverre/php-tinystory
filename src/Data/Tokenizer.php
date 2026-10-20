<?php

declare(strict_types=1);

namespace TinyStory\Data;

use InvalidArgumentException;
use RuntimeException;
use SplPriorityQueue;

/** Byte-fallback BPE with deterministic merge ranks. No external tokenizer engine. */
final class Tokenizer
{
    public const int BOS = 256;

    public const int EOS = 257;

    private const string PIECES = '~ ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+~';

    public int $size { get => count($this->tokens); }

    private array $ranks = [];

    private array $cache = [];

    /** @param list<string> $tokens @param list<array{int, int}> $merges */
    public function __construct(public private(set) array $tokens, public private(set) array $merges)
    {
        if (! array_is_list($tokens) || ! array_is_list($merges) || count($tokens) !== 258 + count($merges) || count($tokens) > 65535 || $tokens[self::BOS] !== '' || $tokens[self::EOS] !== '') {
            throw new InvalidArgumentException('Invalid BPE vocabulary dimensions.');
        }
        for ($i = 0; $i < 256; $i++) {
            if ($tokens[$i] !== chr($i)) {
                throw new InvalidArgumentException('BPE vocabulary must include all 256 byte tokens.');
            }
        }
        foreach ($merges as $rank => $pair) {
            if (! is_array($pair) || ! array_is_list($pair) || count($pair) !== 2 || ! is_int($pair[0]) || ! is_int($pair[1])) {
                throw new InvalidArgumentException('BPE merge must be a pair of integer token IDs.');
            }
            [$a, $b] = $pair;
            $id = 258 + $rank;
            if (isset($this->ranks["$a:$b"]) || min($a, $b) < 0 || max($a, $b) >= $id || in_array($a, [self::BOS, self::EOS], true) || in_array($b, [self::BOS, self::EOS], true) || $tokens[$id] !== $tokens[$a].$tokens[$b]) {
                throw new InvalidArgumentException('Invalid BPE merge.');
            }
            $this->ranks["$a:$b"] = $rank;
        }
    }

    private static function pieces(string $text): array
    {
        preg_match_all(self::PIECES, $text, $matches);

        return $matches[0];
    }

    public static function train(iterable $stories, int $vocabulary = 4096, ?\Closure $progress = null): self
    {
        if ($vocabulary < 258 || $vocabulary > 65535) {
            throw new InvalidArgumentException('Vocabulary must be between 258 and 65535.');
        }
        $frequencies = [];
        foreach ($stories as $story) {
            foreach (self::pieces($story) as $piece) {
                // Prefix prevents PHP from converting numeric string keys to integers.
                $key = 'w'.$piece;
                $frequencies[$key] = ($frequencies[$key] ?? 0) + 1;
            }
        }
        if ($frequencies === []) {
            throw new RuntimeException('Cannot train a tokenizer on empty text.');
        }
        $words = $weights = $counts = $index = [];
        foreach ($frequencies as $piece => $frequency) {
            $id = count($words);
            $word = array_values(unpack('C*', substr($piece, 1)));
            $words[$id] = $word;
            $weights[$id] = $frequency;
            for ($i = 0; $i + 1 < count($word); $i++) {
                $key = $word[$i].':'.$word[$i + 1];
                $counts[$key] = ($counts[$key] ?? 0) + $frequency;
                $index[$key][$id] = true;
            }
        }
        unset($frequencies);
        $queue = new SplPriorityQueue;
        $queue->setExtractFlags(SplPriorityQueue::EXTR_BOTH);
        $push = static function (string $key, int $count) use ($queue): void {
            [$a, $b] = array_map(intval(...), explode(':', $key));
            $queue->insert($key, [$count, -$a, -$b]);
        };
        foreach ($counts as $key => $count) {
            $push($key, $count);
        }
        $tokens = [...array_map(chr(...), range(0, 255)), '', ''];
        $merges = [];
        while (count($tokens) < $vocabulary && ! $queue->isEmpty()) {
            $entry = $queue->extract();
            $key = $entry['data'];
            if (($counts[$key] ?? 0) !== $entry['priority'][0] || $counts[$key] < 2) {
                continue;
            }
            [$a, $b] = array_map(intval(...), explode(':', $key));
            $mergedId = count($tokens);
            $tokens[] = $tokens[$a].$tokens[$b];
            $merges[] = [$a, $b];
            $changed = [];
            // Only words containing this pair can change; update their counts incrementally.
            foreach (array_keys($index[$key] ?? []) as $wordId) {
                $old = $words[$wordId];
                for ($i = 0; $i + 1 < count($old); $i++) {
                    $pair = $old[$i].':'.$old[$i + 1];
                    $counts[$pair] -= $weights[$wordId];
                    unset($index[$pair][$wordId]);
                    $changed[$pair] = true;
                }
                $new = self::mergePair($old, $a, $b, $mergedId);
                $words[$wordId] = $new;
                for ($i = 0; $i + 1 < count($new); $i++) {
                    $pair = $new[$i].':'.$new[$i + 1];
                    $counts[$pair] = ($counts[$pair] ?? 0) + $weights[$wordId];
                    $index[$pair][$wordId] = true;
                    $changed[$pair] = true;
                }
            }
            foreach ($changed as $pair => $_) {
                if ($counts[$pair] >= 2) {
                    $push($pair, $counts[$pair]);
                }
            }
            if (count($tokens) % 256 === 0) {
                $progress?->__invoke('Tokenizer vocabulary: '.count($tokens));
            }
        }

        return new self($tokens, $merges);
    }

    private static function mergePair(array $ids, int $a, int $b, int $merged): array
    {
        $out = [];
        for ($i = 0, $n = count($ids); $i < $n; $i++) {
            if ($i + 1 < $n && $ids[$i] === $a && $ids[$i + 1] === $b) {
                $out[] = $merged;
                $i++;
            } else {
                $out[] = $ids[$i];
            }
        }

        return $out;
    }

    public function encode(string $text, bool $boundaries = false): array
    {
        $result = $boundaries ? [self::BOS] : [];
        foreach (self::pieces($text) as $piece) {
            $key = 'w'.$piece;
            if (! isset($this->cache[$key])) {
                $ids = array_values(unpack('C*', $piece));
                while (count($ids) > 1) {
                    $best = PHP_INT_MAX;
                    $a = $b = -1;
                    for ($i = 0, $n = count($ids) - 1; $i < $n; $i++) {
                        $rank = $this->ranks[$ids[$i].':'.$ids[$i + 1]] ?? PHP_INT_MAX;
                        if ($rank < $best) {
                            [$best, $a, $b] = [$rank, $ids[$i], $ids[$i + 1]];
                        }
                    }
                    if ($best === PHP_INT_MAX) {
                        break;
                    }
                    $ids = self::mergePair($ids, $a, $b, 258 + $best);
                }
                if (count($this->cache) >= 100_000) {
                    $this->cache = [];
                }
                $this->cache[$key] = $ids;
            }
            foreach ($this->cache[$key] as $id) {
                $result[] = $id;
            }
        }
        if ($boundaries) {
            $result[] = self::EOS;
        }

        return $result;
    }

    public function decode(array $ids): string
    {
        $text = '';
        foreach ($ids as $id) {
            if (! is_int($id) || ! isset($this->tokens[$id])) {
                throw new InvalidArgumentException('Unknown token ID.');
            }
            $text .= $this->tokens[$id];
        }

        return $text;
    }

    public function json(): string
    {
        return json_encode([
            'format' => 'php-tinystory-bpe-v1',
            'pretokenizer' => self::PIECES,
            'tokens' => array_map(base64_encode(...), $this->tokens),
            'merges' => $this->merges,
            'bos' => self::BOS,
            'eos' => self::EOS,
        ], JSON_THROW_ON_ERROR);
    }

    public static function fromJson(string $json): self
    {
        $data = json_decode($json, true, flags: JSON_THROW_ON_ERROR);
        if (($data['format'] ?? '') !== 'php-tinystory-bpe-v1' || ($data['pretokenizer'] ?? '') !== self::PIECES || ($data['bos'] ?? null) !== self::BOS || ($data['eos'] ?? null) !== self::EOS) {
            throw new RuntimeException('Unsupported tokenizer format.');
        }
        $tokens = array_map(static function (string $encoded): string {
            $decoded = base64_decode($encoded, strict: true);

            return $decoded === false ? throw new RuntimeException('Invalid token encoding.') : $decoded;
        }, $data['tokens']);

        return new self($tokens, $data['merges']);
    }

    public function hash(): string
    {
        return hash('sha256', $this->json());
    }
}
