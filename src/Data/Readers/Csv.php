<?php

declare(strict_types=1);

namespace TinyStory\Data\Readers;

use Generator;
use RuntimeException;
use TinyStory\Data\Example;

final readonly class Csv implements Reader
{
    public function __construct(private string $completion = 'text', private ?string $prompt = null, private string $separator = "\n\n") {}

    public function read(string $path): Generator
    {
        $stream = fopen($path, 'rb');
        if ($stream === false) {
            throw new RuntimeException("Cannot open CSV: $path");
        }
        try {
            $headers = fgetcsv($stream, escape: '');
            if ($headers === false || count(array_unique($headers)) !== count($headers)
                || ! in_array($this->completion, $headers, true) || ($this->prompt !== null && ! in_array($this->prompt, $headers, true))) {
                throw new RuntimeException('CSV requires unique headers including the configured fields.');
            }
            while (($values = fgetcsv($stream, escape: '')) !== false) {
                if ($values === [null]) {
                    continue;
                }
                if (count($values) !== count($headers)) {
                    throw new RuntimeException('CSV row width differs from its header.');
                }
                $row = array_combine($headers, $values);
                $prompt = $this->prompt === null ? '' : $row[$this->prompt];
                yield new Example($row[$this->completion], $prompt === '' ? '' : $prompt.$this->separator);
            }
        } finally {
            fclose($stream);
        }
    }
}
