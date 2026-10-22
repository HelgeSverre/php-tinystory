<?php

declare(strict_types=1);

namespace TinyStory\Data\Readers;

use Generator;
use RuntimeException;
use TinyStory\Data\Example;

final readonly class TinyStoriesInstruct implements Reader
{
    /** Known damaged source records are excluded explicitly in the pinned dataset definition. */
    public function __construct(private array $excludeRecords = []) {}

    public function read(string $path): Generator
    {
        $index = 0;
        foreach ((new DelimitedText)->read($path) as $document) {
            if (in_array($index++, $this->excludeRecords, true)) {
                continue;
            }
            preg_match_all('/^(Story|Summary|Features|Words|Random sentence|Sentence):[ \t]*/m', $document->text, $matches, PREG_OFFSET_CAPTURE);
            $brief = [];
            $story = null;
            foreach ($matches[0] as $i => [$header, $offset]) {
                $start = $offset + strlen($header);
                $end = $matches[0][$i + 1][1] ?? strlen($document->text);
                $value = trim(substr($document->text, $start, $end - $start));
                $label = $matches[1][$i][0];
                if ($label === 'Story') {
                    if ($story !== null) {
                        throw new RuntimeException('Instruction record contains multiple Story: sections.');
                    }
                    $story = $value;
                } elseif ($value !== '') {
                    $brief[] = "$label: $value";
                }
            }
            if ($story === null || $story === '') {
                throw new RuntimeException('Instruction record is missing its Story: separator or answer.');
            }
            // The release sometimes puts Summary after Story. Normalize every brief before its answer.
            $prompt = ($brief === [] ? '' : implode("\n", $brief)."\n")."Story:\n";
            yield new Example($story, $prompt);
        }
    }
}
