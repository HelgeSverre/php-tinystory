<?php

declare(strict_types=1);

namespace TinyStory\Data\Readers;

use Generator;
use RuntimeException;
use TinyStory\Data\Example;

final readonly class DelimitedText implements Reader
{
    public function __construct(private string $delimiter = '<|endoftext|>')
    {
        if ($delimiter === '') {
            throw new \InvalidArgumentException('The document delimiter cannot be empty.');
        }
    }

    public function read(string $path): Generator
    {
        $stream = fopen($path, 'rb');
        if ($stream === false) {
            throw new RuntimeException("Cannot open corpus: $path");
        }
        $buffer = '';
        try {
            while (! feof($stream)) {
                $chunk = fread($stream, 65536);
                if ($chunk === false) {
                    throw new RuntimeException("Cannot read corpus: $path");
                }
                $buffer .= $chunk;
                while (($position = strpos($buffer, $this->delimiter)) !== false) {
                    $text = trim(substr($buffer, 0, $position));
                    $buffer = substr($buffer, $position + strlen($this->delimiter));
                    if (strlen($text) > 1_000_000) {
                        throw new RuntimeException('Document exceeds 1 MB. Check the configured delimiter.');
                    }
                    if ($text !== '') {
                        yield new Example($text);
                    }
                }
                if (strlen($buffer) > 1_000_000) {
                    throw new RuntimeException('Document exceeds 1 MB. Check the configured delimiter.');
                }
            }
            if (trim($buffer) !== '') {
                yield new Example(trim($buffer));
            }
        } finally {
            fclose($stream);
        }
    }
}
