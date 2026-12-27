# Changelog

All notable changes to **`who??` (`the-project-who`)** are documented in this file.

## [Unreleased]

## [2.0.1] - 2026-12-27

Too little text no longer turns into rules about the person.

### Fixed

- **`learn` invented behaviour rules when it had almost no text.** An indicator without enough matching words has the placeholder score 0.0, and this was read as a low measured score. A text of seven words about shopping gave the person "High Altruism" and "High Openness to Ambiguity", and `chat` was told to speak that way. Now a rule is written only when the person's own texts have at least 100 words and at least 5 matching words for that indicator, the same bar as for the writing style. Otherwise there is no rule.
- **Profiles learned with an older version** may still hold such rules. `chat` and the Python SDK now leave them out, without a new `learn`.
- **The literature search of `learn`** no longer looks for papers about a trait that was never measured.

The bar removes rules without evidence. It does not make the remaining rules a personality test: they still come from counted words.

## [2.0.0] - 2026-12-23

`explain` recognises many more true claims with an AI provider, and still approves no false one in the tests below.

### Fixed

- **True claims were often reported as not shown with an AI provider**, although the right sentence had been found. The second question did not know that "I" in the text is the person named in the claim, and any uncertainty rejected the claim. Now both questions say who wrote the texts, the second one names what is missing, and a doubt is settled with one more question that sees all found passages.
- **Claims with two facts** may rest on two sentences. If only one of the facts is shown, the claim is partly supported and the other fact is listed.
- **Names, relatives and places may stand elsewhere in the same text.** For "I owe you a jar of quinces" the check now also sees "Dear Ottoline" at the top of the letter: all of a short document, or the nearby text and the first and last line of a long one.
- **Numbers written as words count**: "forty-two years" and "kırk iki yıl" show "42 years".
- **Short quotes of two words** such as "I refuse" can show the opposite of a claim.

### Removed

- `confidence_score` and `confidence_rating_str` in the results of `explain`, `ask` and the profile report, as announced in 1.7.0. They described the amount of evidence, not the chance of being right. Use `evidence` and `evidence_alignment_status`.

### Measured

An unseen set about four invented people (two Turkish, two English): 38 true and 37 false claims, written by other AI models and fixed before the first run. One run for each column, with a small AI model as provider:

| | 1.9.0, Claude Haiku | 2.0.0, Claude Haiku | 2.0.0, Gemini 3.5 Flash-Lite |
|---|---|---|---|
| True claims recognised as supported | 15 of 38 | 33 of 38 (87%) | 31 of 38 (82%) |
| False claims reported as supported | 0 of 37 | 0 of 37 | 0 of 37 |
| Opposite claims recognised as contradicted | 14 of 20 | 18 of 20 | 18 of 20 |

The set is small, so one claim is worth almost 3 points, and other providers give other numbers. On the set that was used to find the errors, Gemini 3.5 Flash-Lite recognised 20 of 40 true claims with 1.9.0 and 31 of 40 with 2.0.0, both without a false approval. Claims with two facts are still the weakest: 7 of 11 with Gemini.

### Notes

- A claim takes about two provider calls, and a third one when there is a doubt.
- Without a provider, `explain` still compares words only and misses most claims that say the same thing in other words.

## [1.9.0] - 2026-12-22

Long texts are searched completely. Until now, most of a book was never looked at.

### Fixed

- **With an AI provider, `ask`, `chat` and `simulate` searched only a small part of a long document**, without saying so: at most 150 pieces of each document (17% of a 390,000-character book). They now search every passage by words as well, and join that with the search by meaning. `build-vault` says when a document has more passages than the index holds; `WHO_MAX_INDEXED_PASSAGES` raises the limit.
- **Lines broken at the page width (PDF, plain-text books) are joined again** when a file is harvested, and words split at a line end are repaired. Before, each half line was a passage of its own.
- **Text before a colon is no longer lost in a person's own writing.** "She gave me one rule: never lend a book" was read as a speaker called "She gave me one rule". In a self-authored text a label counts as a speaker only when it comes back.
- **Turkish replies such as "Verilen pasajlar bu soruyu yanıtlamıyor" are recognised as "not in the texts"**, as their English forms already were.
- **`build-vault` before `learn`** no longer says "0 words of the person's own text" but that the words were not counted yet.

### Changed output

- **`ask` gives the model up to 24 passages** (before: 4), and `chat` up to 16. If the model says that they do not answer the question, it is asked once for other words that an answer may contain, and the search is repeated.
- **`ask` shows only the passages the answer cites**, as short excerpts with their file names. "Answer backed by N quotes" counts those; before, it counted every passage found. The SDK result has them in the new field `cited_passages`; `primary_quotes` and `passage_citations` still hold every passage that was given to the model. The checks of the answer use the cited passages.
- **`explain` shows the sentences of a passage that match the claim**, not its beginning. The SDK result still has the whole passage.

### Measured

Two real books, one English and one Turkish (about 390,000 and 410,000 characters), with questions written for this test:

- The passage with the answer reached the model for 96 of 112 questions (1.8.0: 5). For `chat` it was 89, for `simulate` 84. The number of passages was chosen with 44 of these questions, so new questions can do a little worse.
- 40 questions with an answer in the book and 12 without one were answered by the same AI model twice: through who??, and with the whole book in front of it. A third party that did not know which was which gave who?? 37 fully and 3 partly right answers, and the whole book 40 right answers. For the 12 questions without an answer, both said so every time. Neither gave a false answer.
- So for a text that fits into the model, reading all of it is a little more accurate. who?? sends about one sixteenth of the text for a question, also works when the texts are too long for the model, and shows the passages behind the answer.
- The Turkish fix above was found in this test and made before the final score. The test used one AI model, not every supported provider.

### Notes

- **More text goes to the provider:** up to about 20,000 characters for an `ask` question (before: at most 4 passages), and about twice that when the search is repeated. A question can take up to five provider calls (before: two).
- Books and PDF files that were added with an older version must be harvested again to have their lines joined. Then run `learn` and `build-vault`.

## [1.8.0] - 2026-12-22

True claims are recognised more often without an AI provider, topics and concepts are better in Turkish, chat shows its sources, and the unused prediction code is gone.

### Changed output

- **`explain` recognises more true claims without an AI provider.** It compares who does what in one sentence, with the forms of each word ("teaches" / "teach", "bahçesini" / "bahçemi"), and finds short sentences such as "Et yemem.". On 80 invented true claims that were not used while building it, it recognised 58 (1.7.0: 45); of 40 opposite claims it contradicted 35 (1.7.0: 21). The sentences were invented for this test, so results on real texts can differ.
- **Fewer false approvals.** "Supports the bridge" is no longer supported by "I am against the bridge", and another time, another direction, another person, a wish or a negation later in the sentence no longer counts as support. `ask` uses the same rule: one sentence must show the whole claim.
- **Concepts and topics without an AI provider come from the words the person repeats**, not from capitalised words. Turkish word forms count as one ("arılarımı", "arılar" → "arılar"), and Turkish typed without Turkish letters is understood ("cok", "icin"). Function words, greetings, numbers, days and verbs are left out, and so are links and file names. A 25-word text no longer gives "On Saturdays" as a concept but "beehives, house, spring, bicycles, children, street". This affects the offline concept map (`build-vault`), the frequent words in `learn` (`top_characteristic_terms`) and `topics`.
- **Topic names are plain words from the texts** (for example "arılar, bahar, değerli") instead of "X & Related Dynamics". Each topic lists the words used with it in the same sentences, and a topic that repeats an earlier one is skipped.
- **`topics` no longer invents topics.** Without usable text it used to show "analysis, strategy, governance, systems, research"; now it shows none.
- **`chat` sees up to four passages of the person's own text, each up to 500 characters cut at a word** (before: two passages of 250 characters). The check before a reply is unchanged: a reply that the texts do not back is still not shown and not kept in the history.
- **`chat` shows its sources:** under each reply it lists the closest sentences of the person's texts with their file names. A rejected reply lists none.
- **SDK `verify_response`** no longer returns the style-distance numbers (`stylometric_jsd`, `stylometric_fidelity_score`); `stylometric_alignment` holds only `style_gate_passed`. The quotes for and against the reply and `referee_gate_passed` are unchanged.

### Removed

- **The heuristic simulation model** (hand-set weights, Boltzmann/softmax branch probabilities, conformal sets), unused since 1.7: the `who.engine.simulation` package, `Simulator._heuristic_simulate_scenario` and `_heuristic_sweep`, and `compute_boltzmann_gibbs_distribution`. `simulate` and `simulate --monte-carlo` still work with an AI provider; `parameter_ranges` is ignored.
- **SDK `backtest()`** and the Brier backtest, the synthetic parameter recovery and the action-label evaluation behind it (`who.engine.evaluation.backtest`, `parameter_recovery`, `action_labels`, `compute_murphy_brier_decomposition`, `compute_split_conformal_prediction_set`). They did not measure how accurately the twin answers.
- The arena's unused agreement scores and the offline template for the removed Monte Carlo model.
- Tests of the removed code. The tests of what stays were kept, in shorter form where they also covered removed code.

### Notes

- The Target X demo's `generated_mapping_skill.json` was made again with this version (new topic names). The other demo files are unchanged.

## [1.7.0] - 2026-12-22

Every number and label who?? shows can now be explained in one sentence. What was not measured is not shown.

### Changed output

- **`evaluate-profile`** shows counts instead of an overall score: the person's own words and sources, the profile quotes found word for word in the texts, the index and its own-passage check, other speakers' passages in the index (should be 0) and missing profile files. It ends with "this checks the profile's data; it does not measure how accurately the twin answers". `evaluation_verdict` is now a data status: an index problem (`MISSING_INDEX`, `INVALID_INDEX_RECORDS`, `INDEX_INCOMPATIBLE`, `EMPTY_INDEX`), `TOO_LITTLE_TEXT`, `PROFILE_FILES_MISSING` or `DATA_COMPLETE`. `overall_evaluation_score`, `profile_consistency`, `hallucination_rate` and the retrieval score are gone. `revoke-source` reports the same status.
- **`explain`, `ask`, `chat`, the MCP tools and the generated files show no percentages.** `explain` shows the answer (Supported, Contradicted, Contested, No evidence…) and "Evidence: N passage(s) for, M against, from K source(s)", plus what checked it (words only, or words and the AI provider).
- **`ask` without an AI provider** lists the closest passages and says that there is no written answer (`evidence_status: PASSAGES_ONLY`). It no longer writes a template answer.
- **`simulate`, `simulate --monte-carlo`, `compose` and `arena` need an AI provider.** Without one they print what is needed (`who-twin init`), say that `explain` and `ask` work without a provider, and exit with code 1. A provider that fails gives an error, never a template answer.
- **`simulate`** shows the provider's answer and the passages it cites. **`simulate --monte-carlo`** shows how many usable answers took each stance (for example "Would accept: 3 of 4") and how many passage citations were valid. **`arena`** shows the debate and a summary in words; the physics numbers and consensus percentages are gone.
- **`learn`** shows each indicator as a count or "not enough data". A writing style is named only from at least 100 own words and 5 hedging or certainty words; otherwise it says "not enough text (N words)". The social-orientation label is gone.
- **Thin profiles.** A profile with fewer than 100 own words is shown as `THIN (N words)` in `targets`, `doctor`, the SDK (`get_profile`, `list_targets`) and MCP `who_get_profile`. It still works.
- **`mindset_summary.md` and `character.json`** contain only what the texts show: word counts, main ideas from the concept graph, the person's own quotes and the counted indicators. Invented adjectives, a default voice and unmeasured labels are gone, and labels never reach the prompts.
- **`psych-insights`** shows the counts; the written report needs an AI provider. **`graph`, `monitor` and `drift`** use plain words and show no scores.
- Plain words everywhere: help pages, panels, generated files and MCP descriptions no longer use physics, game-theory or statistics terms.

### Fixed

- **Words from two passages no longer add up to "Supported".** From "I repair cars" and "I sell clocks", the word check confirmed "Sells cars". Now one sentence must show the whole claim, or one sentence for each part ("repairs cars and sells clocks"); otherwise the answer is Partly supported and names what is missing.

### Deprecated

- `confidence_score` and `confidence_rating_str` in the `explain`, `ask` and SDK results are still returned but no longer shown. They will be removed in 2.0. Use the new `evidence` field (`supporting`, `contradicting`, `sources`, `checked_by`).

### Notes

- Plain `simulate` makes one grounded call with the six closest passages. `--monte-carlo` runs the evidence ensemble.
- The heuristic simulation code is still in the package but no command uses it. It will be removed in 1.8.
- The Target X demo files were made again with this version.

## [1.6.8] - 2026-12-22

### Added

- **`who-twin demo`** adds the fictional Target X profile to your profiles folder. The demo is now part of the PyPI package, so who?? can be tried without your own texts. An existing `target_x` profile is not changed without `--force`.

### Fixed

- **Texts that are not UTF-8 are read correctly.** Turkish files saved by older Windows programs (cp1254) and UTF-16 files were stored with broken letters, without a warning. who?? now detects the encoding of imported documents, chats and exports and says so when a file was not UTF-8. Harvest such files again to repair a profile.
- **Two files with the same name no longer overwrite each other** when they are harvested from different folders. This affected documents, scanned images, social texts and above all WhatsApp exports, which are all called `_chat.txt`. Harvesting the same file again still updates it. A hash of the file's location is stored, never the location itself.
- **`revoke-source --file-name`** asks for the exact source when several were imported from files with the same name, instead of removing all of them.
- **The harvest command in the README quick start works.** It lacked `--authorship`, so the next step ended with an empty profile.

### Changed

- **New default models.** Gemini: `gemini-3.5-flash-lite`, because Google offers the 2.5 models only to projects that already used them. OpenAI: `gpt-6-luna`, because `gpt-4o-mini` closes on 2027-01-14. OpenRouter: `google/gemini-3.5-flash-lite`. `GEMINI_MODEL`, `OPENAI_MODEL` and `OPENROUTER_MODEL` still choose another one. The embedding models are the same, so no index has to be rebuilt.
- A Gemini model that a key cannot use is tried once per run, not before every answer, and who?? says which model it uses instead.
- An answer that Gemini cut off at the output limit counts as a failed call and is not shown as an answer.
- The question about who wrote the texts is in English like the rest of the command line.
- **New README** with a cover image, real program output and a shorter start. Its images and links also work on the PyPI page. An old terminal image that showed invented results is gone.

## [1.6.7] - 2026-12-22

### Fixed
- **True claims were called contested because of a conflict that only the words showed.** "Drinks tea instead of coffee at breakfast" looked like a conflict with "I never drink coffee at breakfast. Tea is what I drink." Such mixed results never reached the meaning check, and a claim that the meaning check had shown stayed contested. Now the claim is checked by meaning, and each supposedly conflicting sentence gets its own question. If the provider says that a sentence really states the opposite, or gives no clear answer, the result stays `CONTESTED`.
- **"..., and she doesn't ..." is now split into its own part**, so each half of a long claim can be shown by its own passage.
- **Claims with a contrast** ("instead of", "rather than", "yerine", "değil") could not be shown by the very sentence that states them, because the word check rejected it. For these claims the provider's two answers decide. For every other claim the word check can still reject a quote.
- **Other people's words in an interview were stored as the subject's.** With `--authorship interview`, the introduction, the second paragraph of a question and the reporter's closing lines counted as the subject's own words when they had no speaker label. Now an unlabelled paragraph after an answer belongs to the subject only if it speaks in the first person, and an interview without any label is not taken as the subject's words. `harvest` says how to label the turns. **Harvest interview sources again:** files stored by earlier versions keep the wrong labels.
- **Turkish denials were read the wrong way round.** "Toplantıya geç kalmaz" was contradicted by "Asla toplantıya geç kalmam", and "toplantıya geç kalır" agreed with it. A negative verb at the end of a clause now denies the clause once, with or without "asla", "hiç" or "hiçbir zaman", and more negative endings are recognised ("-mıyoruz", "-medik", "-mezler", "-meyeceğim").

### Changed
- **Unconfirmed support is at most partial.** When the AI provider was asked and gave no confirmed answer (the call failed, the quote was not verbatim, or its two answers differ), matching words alone gave `SUPPORTED`. The result is now `PARTIALLY_SUPPORTED`. Offline nothing changes.

### CI
- **The built wheel is installed and used on every push**, outside the repository: a small profile is built and asked about. Before, only its file list was checked, and only at release time.
- **The tests for the Gemini SDK and ChromaDB now run in CI.** They were skipped there, because the packages were not installed. In that job a skipped test is a failure.
- **Tests cannot reach the network.** An attempt fails the test.
- **A release is refused** unless CI, lint and commit hygiene are green on `main` for the same commit.
- Faster installs and parallel tests. Every push tests all Python versions on Linux and two on Windows; the other Windows versions and macOS run weekly.

## [1.6.6] - 2026-12-21

### Fixed
- **True claims that need two or three passages** ("bakes at night and gives the leftovers away") could not be shown by meaning, because the provider had to find one passage that says everything. It may now cite up to three passages, and every quote must really be in one of them. When two parts of a claim rest on the same sentence, it is shown once.
- **The second question saw the quote without its passage.** "I never finish one" does not say "a crossword" on its own, so the provider answered "unclear" and a true claim stayed unproven. The confirmation now sees the quoted sentences together with the passages they come from, and still no other passage.
- **A failed claim embedding was silent.** When the provider could not embed the claim (quota, network), passages were found by words only, and the result did not say so. The result now has `"passage_search": "words (embedding failed)"`, and `who-twin explain` prints a warning.

## [1.6.5] - 2026-12-19

Found with 40 claims that another AI model wrote from the fictional demo person's passages alone, without seeing the code.

### Fixed
- **Support by words is now checked for meaning too.** "Requires captains to explain a cancelled crossing" shares nearly every word with "Every captain may cancel a crossing without explaining it", so it was `SUPPORTED`. When the AI provider may see the passages, it now reviews word-level support as well. If it shows the opposite, the result is `CONTESTED`. If it finds no passage that states the claim, the result is `PARTIALLY_SUPPORTED`. Offline nothing changes.
- **Forms of one English word now count as one** ("explain" / "explaining", "cancel" / "cancelled"), as Turkish forms already did.
- **A true claim was reported as contradicted** when both texts deny something different: "keeps passenger decks camera-free" against "cameras watch the engine room, never the passenger deck". "-free" and "free of" now count as a denial, and two denials of different things are no longer a conflict of words.
- **Compound claims are checked part by part** ("lets children ride free and refuses to charge tourists more"). Each part needs its own quote. A part that no passage shows makes the claim `PARTIALLY_SUPPORTED`.
- **The meaning check no longer credits the person with what others proposed** ("they suggested charging tourists more" is not "she suggested it").
- **A failed meaning check was silent.** When the provider did not answer (for example a used-up daily Gemini quota), `explain` quietly fell back to the word check. The result now says `"evidence_check": "words (meaning check failed)"`, and `who-twin explain` prints a warning.

## [1.6.4] - 2026-12-16

### Fixed
- **False support when only the verb was wrong.** "Sells customer addresses" was `SUPPORTED` by "I delete customer addresses after ninety days", because every other word matched and the verb was not checked. This affected `explain` and the `claim_checks` of `ask`, in English and Turkish. The claim's verb now needs evidence too: without it the claim is at most `PARTIALLY_SUPPORTED`, with the verb in `unverified_details`, unless the meaning check of the AI provider settles it. In "artırıp düşürmüyoruz" the final negation also covers the first verb. Offline, a true claim with a synonym ("Removes customer addresses") is now `PARTIALLY_SUPPORTED` as well.
- **True claims reported as contradicted.**
  - In "prefers short texts to long reports" (also "over" and "A'yı B'ye tercih eder") both things counted as wanted, so "I do not read long reports" looked like a conflict.
  - "Does not keep addresses for long" conflicted with "I delete addresses after ninety days", because only one of them has a negation. A negation now counts only when the other text uses the denied verb.
  - If the words look like a conflict but the provider finds no passage that says the opposite, the result is `TOPICAL_OVERLAP_ONLY`.
- **Gemini calls could hang for minutes.** They had no time limit. A request now ends after 30 seconds, and after two unanswered requests the call stops with a clear message. `WHO_PROVIDER_TIMEOUT` (seconds, at least 10 for Gemini) now works for every provider. Claude calls are repeated once instead of twice.
- A failed Gemini image request no longer writes the API key to the debug log.

## [1.6.3] - 2026-12-14

### Added
- **`explain` understands evidence in other words.** The word check cannot see that "we publish what went wrong on the pier board" supports "publicly discloses safety incidents". When words do not settle a claim, the active provider now compares the meaning. Its word alone is not enough: it must quote the deciding sentence exactly, the program checks that the sentence is really in the passage, and a second question that shows only that sentence must give the same verdict. Numbers, names and "only" that the sentence does not contain make the claim `PARTIALLY_SUPPORTED`. If the two checks disagree, the claim is `CONTESTED`.
  - **What is sent:** the passages found for the claim. This happens only if the search index was built with the active provider, which has then already received these passages, or if the provider runs on this computer. Otherwise `explain` still sends only the claim.
  - New result fields: `evidence_check` (`words` or `meaning`) and `deciding_quote`.
- `ask` returns `answer_check`. The provider checks whether the answer really answers the question from its passages, which takes one more call per answer.

### Fixed
- **Gemini silently used another embedding model when a call failed.** Vectors of two models cannot be compared, although these two have the same size, so an index could mix both without any sign, and a question could fall back to word search. A passing error is now retried with the same model. If it lasts, `reindex` fails and keeps the old index, and `build-vault` builds the whole index offline and says so. An index built before this version may be mixed; `who-twin reindex --target "Name"` makes sure that it is not.
- Adding passages to an index that was built with another model is refused instead of mixing the two.
- **`explain` on a profile with Turkish and English texts** never translated the claim, so evidence in the other language was missed. Such a claim is now checked in both languages. Word search in `ask` also tries the other language.
- **Wrong label in `ask`.** "The passages do not say ..." followed by something related was labeled `EVIDENCE_MATCHED`; it is now `NO_DIRECT_ANSWER`. An answer that draws its conclusion from an unrelated passage is `ANSWER_NOT_SUPPORTED` with at most 10% confidence, and the command line warns about it.

## [1.6.2] - 2026-12-14

### Added
- **`who-twin reindex --target "Name"`** rebuilds only the search index with the active AI provider, for example after switching providers. The knowledge graph and the profile stay as they are. If the provider cannot create embeddings, the command fails and the old index is kept. It says when passages are sent to a cloud provider.
- `who-twin targets` and `who-twin doctor` show profiles whose index does not match the active provider.

### Changed
- **The message about an incompatible index is in plain words:** what happened, what it changes (word search only) and the one command that fixes it. `evaluate-profile` prints it too. If only the embedding call for a question failed, the message says that instead of advising a rebuild.

### Fixed
- **With `chromadb` installed, switching to a model with another vector size could not be repaired.** `build-vault` reported success, but ChromaDB had refused the new vectors and semantic search stayed off. The new vectors now go into a second collection that replaces the old one when it is complete.
- An index that was built before `chromadb` was installed, such as the bundled demo's, was silently ignored afterwards. It is used again until the next rebuild.
- A failed embedding call of OpenAI-compatible providers (OpenAI, Ollama, Mistral) was not recognized, so an index of offline vectors could be saved under the provider's name. Such an index is now labeled as offline. `OPENAI_EMBEDDING_MODEL` and similar settings are recorded in the index; a profile built with such a setting before this version may ask for one `reindex`.

## [1.6.1] - 2026-12-14

### Fixed
- **Turkish claims about an English corpus no longer fail on synonyms.** "Değişiklik" was translated as "modification" while the subject wrote "revisions", so a true claim was only `PARTIALLY_SUPPORTED` and a false one could be `UNSUPPORTED` instead of contradicted. `explain` now asks the provider for other translations of the claim's nouns and adjectives, adds a small built-in dictionary, and compares each passage in the words that the passage uses. Only the claim is sent, never the corpus. Stance verbs, negations, names and numbers are never replaced, so the direction of a claim cannot change. The choices are listed in `translation_word_choices`.
- **False support when only the last word was wrong.** "Rejects the unilateral ceasefire" was `SUPPORTED` by "I reject unilateral contract revisions", because the last word of an English claim and the first word of a Turkish one were not checked. It is now `PARTIALLY_SUPPORTED` with `ceasefire` as the unverified detail.
- The claim's own verb ("They want ...") is no longer listed as an unverified detail, and "objects to" counts as opposition.
- "Trust is never granted on goodwill" was read as if "trust" were a verb, so it could support "Gives trust based on goodwill" and contradict "Never grants trust on goodwill". Both directions are now correct.

## [1.6.0] - 2026-12-14

### Added
- **One evidence check for `explain`, `ask`, `chat` and `simulate` (`who.engine.claim_verifier`).** Text is split into atomic claims, and each claim is compared with the subject's own passages by who takes which stance towards what, not only by shared words. "Rejects empirical verification" shares its words with "I require empirical verification" and was reported as `SUPPORTED`; it is now `CONTRADICTED_BY_CORPUS`. A claim about someone else ("Partners require ...") is at most `PARTIALLY_SUPPORTED`, and a topic that a passage only mentions as bad or as the rejected alternative no longer counts as support.
  - `explain` returns `atomic_claims` with a status for each part of a compound claim.
  - `ask` returns `claim_checks` and `contradictions`; an answer that reverses its cited passage gets `ANSWER_CONTRADICTS_EVIDENCE` and at most 10% confidence.
  - `chat` blocks replies that reverse a documented stance; `simulate` does not count such samples (`reaction_contradicts_evidence`).
  - The check is lexical and knows a limited list of English and Turkish stance verbs. It is not a general language-understanding model.
- **Turkish and English across languages.** A claim or question in another language than the corpus is translated by the active provider before it is compared or searched (only the claim or question is sent, not the corpus). Offline, `explain` answers `LANGUAGE_MISMATCH` instead of calling the claim unsupported. Turkish words with different suffixes ("denetim" / "denetimleri", "değişiklik" / "değişikliğini") now match.
- **`who-twin init`.** Guided setup: choose a provider, save it to `.env` (the key is never printed), add a folder of texts and build the first profile. It asks who wrote the texts and never turns on literature search by itself. Every step also has an option for scripts (`--yes`).

### Changed
- **OpenAI-compatible providers (OpenAI, Ollama and others).** Retries on rate limits and server errors, clear error messages without the API key, support for OpenAI models that reject `max_tokens` or `temperature`, and a longer timeout for local models (`WHO_PROVIDER_TIMEOUT`).
- **Privacy: a local provider never falls back to the cloud.** With `WHO_PROVIDER=ollama` (or `vllm`) and the server not running, who?? used any cloud key it found. It now uses offline mode and says so.

## [1.5.5] - 2026-12-14

### Fixed — honest answers are no longer punished
Found by running 1.5.4 against a real LLM (Gemini) on the fictional Target X demo.

- **Chat keeps "my records do not say".** An honest abstention to a biographical question was rejected and replaced by an unrelated quote marked as supported. The abstaining sentences are now kept (`alignment_status: ABSTAINED`); anything else in a reply that failed the gate is dropped, and an abstention that introduces a number or a proper name is still rejected. When the model invents a personal fact, the reply says it cannot be verified instead of quoting an unrelated passage. Questions about home, family, age or origin are answered only when the corpus contains a personal statement or the reply itself is well supported.
- **`ask` does not score "no information" like evidence.** Answers that say the passages do not cover the question get the new status `NO_DIRECT_ANSWER` and a confidence of at most 15% (previously `EVIDENCE_MATCHED` with about 48%).
- **`explain` and short names.** Short parts of the target's name (the "X" in "Target X") were reported as unverified details, so a fully supported claim was only `PARTIALLY_SUPPORTED`.
- **Reply language.** `ask` and chat now state the language of the current question in the prompt, so Turkish questions get Turkish answers even when the passages or the chat history are in another language. The `ask` message for missing evidence is Turkish for Turkish questions.
- **No invented confidence numbers in chat.** Phrases such as "Confidence Score: 95%" are removed from chat replies.
- **Offline `ask`.** The branch that prefers lexical evidence offline compared the provider's display name instead of its id and never ran.
- **CI** now also tests Python 3.14 and 3.15, which the package already advertised.

## [1.5.4] - 2026-12-14

### Fixed — evidence and accuracy gates
An external review of 1.5.3 reported that several paths accepted claims, numbers or citations that the source text does not support. Each report was reproduced before it was fixed, and each fix has a regression test (`tests/test_154_*.py`).

- **Literature statistics (`who.learn.research.extraction`).** The source text is now the only authority for r, N and p. A model-reported value that disagrees with the source (for example r = −0.91 or N = 99,000 for a paper that reports r = .12, N = 120) is flagged `NEEDS_REVIEW`, the source value is kept, and the finding is excluded from weight updates. A model-reported confidence can only lower the deterministic default, never raise it.
- **Scientific referee (`who.learn.scientific_referee`).** A study must mention the construct under review before it can count (new tier `REJECTED_IRRELEVANT`); each marker is judged only on papers that address its own keywords. The bonus for agreeing with the default prior r = 0.25 is removed (it favoured expected results; a reliable null result is no longer penalised). `GOLD_STANDARD` requires a positive relevance check.
- **`ask` (`who.engine.oracle`).** An answer citing a passage reference that was not retrieved (for example `[P999]`) is rejected with `INVALID_CITATION` and confidence 0. An answer that cites none of the retrieved passages is marked `UNCITED_ANSWER` and capped at 25%. Offline answers now cite `[P#]` references.
- **Ensemble simulation (`who.engine.ensemble_simulator`).** A sample counts as a vote only if it cites at least one shown passage and invents none. Invalid citations, empty citation lists, a non-list `cited` value (previously a `TypeError`) and unparseable output are reported as `INVALID_SAMPLE` / `UNPARSEABLE` and do not vote. When no sample is valid, the result is `NO_VALID_SAMPLES` with `dominant_stance: null` (previously `OK` with `ACCEPT`). Passages without an explicit `TARGET_PRIMARY` speaker or a source id are no longer admitted to the evidence pool. The test that expected `OK` for all-unparseable output was changed on purpose.
- **`explain` (`who.engine.explainability_engine`).** Claim details that no supporting passage mentions (restrictive qualifiers such as "only"/"sadece", days, places, numbers, proper names, inner content words) downgrade a supported claim to the new status `PARTIALLY_SUPPORTED`, list the details under `unverified_details`, and cap the confidence. "Requires empirical verification only on Sundays" is no longer `SUPPORTED`.
- **Chat biography gate (`who.engine.evaluation.fidelity`).** The personal-claim detector now also covers family members, birth year and age, names, origin, marital status, jobs and dated life events (Turkish and English), so replies such as "Benim adım Zümrüt" or "benim iki kızım var" are no longer accepted on social turns or written to chat history.
- **Empty corpus (`learn`, `build-vault`).** With 0 passages attributed to the target, both commands stop with `EMPTY_CORPUS` and exit code 1 instead of writing a profile made of built-in defaults. The profiler no longer fills empty topics with "systems / research / methodology".
- **Offline means offline (`learn`).** With `WHO_PROVIDER=offline`, literature APIs (arXiv, PubMed, Semantic Scholar, Crossref) are no longer queried; `--research` opts in, `--no-research` opts out with any provider. The help text now states that queries may include up to two top topic keywords from the corpus.
- **Offline chat.** A Turkish message gets a Turkish offline reply, and the offline reply no longer asserts a fixed persona ("analytical clarity…"); it only points to the subject's own closest statement.
- **Temporal checks.** The chronological backtest excludes undated documents instead of placing them last (where they acted as future data) and lists them under `undated_documents_excluded`. The future-perturbation leakage gate now perturbs every field of future turns, so a feature that reads a future `observed_action` is detected.
- **Lexical indicators (`who.learn.feature_extractor`).** An indicator needs at least 20 words and 2 matching markers; two words such as "Asla asla" now give `INSUFFICIENT_DATA`. `HIGH_MANIPULATION_RISK` additionally requires the lower bound of the 95% interval to be at least 0.50.
- **`doctor` on a fresh install.** A missing `profiles/` directory is reported as `NOT INITIALIZED` (created by the first `harvest`) instead of a critical failure; only an unwritable location fails.

## [1.5.3] - 2026-12-11

### Added — release guardrails
Automatic checks so that a release can no longer go out with wrong commit metadata, a moved tag or a version mismatch.

- **Release preflight (`.github/workflows/release.yml`).** A new first job, `Release Preflight`, runs `scripts/release_preflight.py`: the tag must equal the version in `pyproject.toml` and `who.__version__`, `CHANGELOG.md` must have a heading for it, and the version must not already be on PyPI. Published versions and their tags are immutable: a fix needs a new patch version, never a moved tag. Build, publish and the GitHub Release all depend on it, so a re-pushed tag now fails early with a clear message instead of failing at the PyPI upload.
- **Commit hygiene (`.github/workflows/commit-hygiene.yml`).** Checks every commit reachable from the pushed revision or PR head (`scripts/check_commit_hygiene.py`): author and committer names and emails must not be assistant identities or `noreply` addresses, and no co-author or session attribution trailer may name one. Two exceptions: the maintainer's own GitHub noreply address, and GitHub's web-flow committer (`GitHub <noreply@github.com>`, commits made in the GitHub web UI) on commits authored by the maintainer. Commit subjects are not matched, so commits that name the LLM provider still pass.
- **Local git hooks (`scripts/git-hooks/`).** `commit-msg` rejects attribution lines in commit messages. `pre-push` blocks a push unless every pushed commit is authored and committed by the maintainer (the web-flow committer is accepted on maintainer-authored commits) with clean metadata, no existing `v*` tag is moved or deleted, a new tag passes the preflight, the unit tests pass and ruff passes. Install with `scripts/install-git-hooks.sh` or `scripts/install-git-hooks.ps1`.
- **Lint** now also covers `scripts/`.

## [1.5.2] - 2026-12-11

### Removed — unverified literature statistics
Removed unverified literature statistics from the built-in reference catalog and from everything that displayed it. Earlier releases shipped ten "calibrated weights" and seven reference "papers" with correlations (r = 0.36–0.52), sample sizes, confidence scores and p-values that the cited papers do not report, and six DOIs that could not be verified (their titles were invented). These values reached `psych-insights` reports, the LLM prompt, the CLI weights table and `retrieved_academic_literature.json`.

- **Reference catalog (`who.learn.research.benchmarks`).** Rebuilt from six references checked against Crossref (authors, title, journal, year, DOI): Tackman et al. 2019; Tausczik & Pennebaker 2010; Webster & Kruglanski 1994; Kahneman & Tversky 1979 with Tversky & Kahneman 1992; Paulhus & Williams 2002 with Jones & Paulhus 2014 (SD3); Graham et al. 2011. They are tagged `THEORETICAL_BACKGROUND_NO_EFFECT_SIZE` with `r`, `N` and confidence set to `None`. The only effect size kept is the one the paper reports: I-talk and depression, r = .10, 95% CI [.07, .13], N = 4,754 (Tackman et al., 2019), tagged `VERIFIED_PUBLISHED_EFFECT`. The "Bayesian Meta-Analytic Calibration" claim is gone from the catalog metadata.
- **Existing weights stores.** `scientific_weights.json` files with an older schema, or that cite a removed DOI, are migrated on first use: old reference priors are replaced by the verified catalog; effect sizes extracted from retrieved papers are kept.
- **No padding.** `research_markers` no longer adds reference entries when a live search finds fewer than six papers (same principle as H5 in 1.5.1), and reference entries are never turned into findings with r/N.
- **Display.** `psych-insights` (report, LLM prompt and result), the CLI table and the research tables show "no verified effect size (theoretical basis only)" instead of numbers for background references. Stale entries from older stores (legacy priors, removed DOIs, padded literature records) are filtered or stripped of numbers. The prompt no longer asks the model for numeric confidence scores.
- **Referee default prior.** When no retrieved study reports an effect size, `consensus_r` (0.25) is labelled `consensus_source: UNINFORMATIVE_DEFAULT_PRIOR` with `consensus_is_default_prior: true`, and behavioral boundaries report it as `default_prior_r`, not as `meta_analytic_consensus_r`.
- **Citations.** Corrected the Kahneman & Tversky (1979) title and the SD3 attribution (Jones & Paulhus, 2014) in the behavioral rules. Every rule and boundary now carries a `threshold_basis` note: thresholds are who?? heuristics, not values from the cited papers. The reference distributions are no longer described as normative data from SD3/NFCS/PANAS. The loss-aversion default 1.85 is documented as a heuristic (Tversky & Kahneman 1992 report a median λ ≈ 2.25 for monetary gambles). The music/personality disclaimer no longer quotes an unverified r range.

Locally generated, git-ignored stores (for example `profiles/scientific_weights.json` and per-profile `retrieved_academic_literature.json`) keep their old contents until they are regenerated; the weights store is migrated automatically the next time the researcher runs, and `psych-insights` filters stale entries when reading.

## [1.5.1] - 2026-12-11

Bug-fix release from a full bug hunt on 1.5.0. The focus is evidence honesty (AGENTS.md §3) and failing cleanly.

### Fixed — critical / high
- **Contradiction check (C1).** The fidelity gate flagged any reply sharing two words with a corpus line and differing in sentence-level negation, so even a verbatim corpus quote was reported as `CONTRADICTED_BY_CORPUS`. A new `who.engine.stance` module scopes negation to the clause and to the claim it governs ("do not reject X" no longer negates X), requires the same topic and an opposite stance, and never flags a sentence that appears verbatim in the corpus.
- **`explain` (H1, H2).** The CLI now shows an *Evidence Status* row (SUPPORTED / CONTESTED / CONTRADICTED BY CORPUS / TOPICAL OVERLAP ONLY / UNSUPPORTED) and an assessment line, and no longer phrases unsupported claims as observed patterns. Evidence is classified per sentence with the stance module: supported, contradicted and unrelated claims get different statuses, unrelated claims get confidence 0 and no borrowed quotes, contradicted claims get a low capped score.
- **`graph` (H3)** reads the legacy `graph_metrics.json` schema shipped with the demo (`top_influencers`) instead of printing an empty table.
- **Missing profiles (H4).** Every command that reads a profile (`ask`, `explain`, `simulate`, `compose`, `chat`, `psych-insights`, `evaluate-profile`, `topics`, `graph`, `graph-export`, `accounts`, `sources`, `monitor`, `arena`, `network`, `research -t`) exits non-zero with `Error: Target profile '…' not found` instead of producing plausible output for a person with no data. Empty target names are rejected. MCP tools return JSON-RPC `-32004 NOT_FOUND` for missing profiles and a clear error for missing required arguments.
- **Academic research (H5).** Failed or empty repository queries no longer return hard-coded baseline psychology papers as results. `research_topic` returns `status` `COMPLETED` / `PARTIAL` / `NO_RESULTS` / `FAILED` and `source_errors` (HTTP status codes and exceptions are recorded and logged). `who-twin research` prints the errors and exits 1 on `FAILED`. Example 03 prints the status and uses the correct paper fields.
- **Example 05 (H6)** prints the evidence-bootstrap ensemble result (stance distribution, agreement, citation validity, example reaction) when a provider is configured and the heuristic result offline, instead of a page of `None`. It now runs 8 samples. `docs/sdk-reference.md` documents both schemas.
- **`compose` (H7)** grounds all three prompts in the profile's mindset summary and the subject's own relevant passages, states that the recipient is an individual person (not a company), and forbids invented statistics, citations and attributed views. The result includes the passages used.
- **`psych-insights` (H8)** no longer lets the model supply literature: the prompt forbids statistics and citations not listed in it, and a post-filter removes any `r =` value or DOI that was not retrieved or calibrated (`[unverified statistic removed]`). The result reports `unverified_items_removed`.
- **`research --ingest` (H9)** requires an explicit `--topic` (topic-model labels are not search queries). Ingested papers carry `who_provenance` front matter with `authorship_mode: third_party` and `speaker: BIBLIOGRAPHIC_CONTEXT`, and are registered in `vault/source_manifest.json`, so `sources` lists them and `revoke-source` can remove them. Without `--topic` and without a topic model, `research -t` asks for `--topic` instead of searching for the person's name.

### Fixed — medium / low
- Read-only demo errors (`ProfileSlugCollisionError`) and strict-provider failures (`WHO_STRICT_PROVIDER=1`, new `ProviderCallError`) print a one-line `Error:` and exit 1 instead of a traceback, for every command (M1, M4).
- `doctor` says the API key is *configured, not verified* (M2).
- An unknown `WHO_PROVIDER` / `LLM_PROVIDER` value logs a warning listing valid providers (M3). Provider configuration warnings are logged once per process (L6).
- When a configured provider fails and the offline fallback is used, the answer says which provider failed and why instead of "Configure an API key" (M4). Gemini failures include the last underlying error, with the API key redacted.
- The incompatible-vector-index warning is logged once per index and explains how to rebuild (including the read-only demo) (M5). `topics` on the demo explains why `learn` is refused (M6).
- `monitor --drift` reports `INSUFFICIENT_BASELINE` when the profile has no learned feature baseline instead of comparing against placeholder values, and no longer labels a calibration drop with falling dogmatism as `DOGMATIC_HARDENING`. The write-up prompt forbids extra invented metrics (M7).
- `revoke-source --account-id` on an account with no ingested sources reports success (M9).
- `link-account` says *registered* (ownership is not verified automatically) instead of "Linked Verified Account"; `sync-accounts` prints a warning for each account that ingested nothing, with the reason (M10).
- `purge` refuses the protected Target X demo unless `WHO_ALLOW_DEMO_WRITE=1` (M11).
- Simulation footers no longer claim "out-of-sample Brier verification" for a scenario (M12).
- `chat --mode` only accepts `autodetect`, `formal` or `informal` (M13). `arena` rejects duplicate participants and `--rounds` outside 1–5.
- `docs/getting-started.md`: `--source` → `--sources` (L1). The graph build log explains why the node count can exceed the extracted entity count (L2).
- Grounded chat quotes are cut at a word boundary (L4). `psych-insights` distinguishes a missing graph file from a legacy file without dissonance data (L3).
- `learn` and `topics` say whether BERTopic or the TF-IDF fallback produced the topics (L5).
- `docs/sdk-reference.md` documents `simulate_ensemble`, `get_target` and the research `status` values (L7). Classifiers list Python 3.14 and 3.15 (L10).

### Changed
- README "What it is not" now describes what the tool does: a character analysis from the person's own texts and cognitive-science literature, used to predict how they would respond; grounded in their own words but never certain; not a mind reader, clinical diagnosis tool or surveillance tool.

### Tests
- New `tests/test_evidence_honesty_fixes.py` (offline, mocked provider and repositories) covers C1, H1–H9 and the medium fixes. Tests that relied on live arXiv or on missing profiles being accepted were updated.

## [1.5.0] - 2026-12-10

### Changed
- **The CLI command is now `who-twin`.** The old `who` name clashes with the built-in `who` command on Linux and macOS (which lists logged-in users) and often lost on `PATH`. `who` still works as a deprecated alias that prints a notice to stderr and will be removed in a future release. `python -m who.cli` keeps working everywhere. The Docker image entrypoint and MCP config examples now use `who-twin`.
- **Claude is the default provider.** `AnthropicProvider` now uses the official `anthropic` SDK, defaults to `claude-opus-5-5` (override with `ANTHROPIC_MODEL`), no longer sends `temperature` (rejected by current models), applies a 16k `max_tokens` floor for adaptive thinking, supports `ANTHROPIC_EFFORT`, enables server-side refusal fallbacks by default (`ANTHROPIC_FALLBACKS=off` to disable) and raises on refusals instead of returning empty text. Provider auto-detection now checks Anthropic first.
- **Gemini is optional.** `google-genai` moved from core dependencies to the `[gemini]` extra; the Gemini provider keeps working over plain HTTP without it. `docker-compose.yml` defaults to `WHO_PROVIDER=anthropic`.
- **Monte Carlo simulation replaced by an evidence-bootstrap ensemble when an LLM is configured.** `simulate_monte_carlo` (SDK, `who simulate --monte-carlo`, MCP `who_simulate`) now asks the twin to react to the scenario over up to 20 bootstrap slices of the subject's own passages and reports the stance distribution, agreement, entropy, citation validity and the passages behind each stance. The hand-tuned utility sweep remains only offline or with `WHO_SIMULATION_MODE=heuristic`, and is labeled `experimental`.

### Added
- `CognitiveTwin.simulate_ensemble()` and `who.engine.ensemble_simulator.EnsembleSimulator`.
- Local multilingual embeddings for Claude users via the `[local-embeddings]` extra (`sentence-transformers`, default `paraphrase-multilingual-MiniLM-L12-v2`, override with `WHO_LOCAL_EMBEDDING_MODEL`).
- `WHO_STRICT_PROVIDER=1` makes provider failures raise instead of silently falling back to offline synthesis.
- `compute_softmax_action_distribution` in `who.engine.simulator` (the old `compute_boltzmann_gibbs_distribution` name remains as an alias).

### Changed (honest terminology and documentation)
- **Heuristic scoring is described as what it is.** The offline simulator scores actions with hand-set heuristic weights and turns the scores into probabilities with a temperature-scaled softmax; the Swarm Arena reports a weighted disagreement score and a mean agreement score. CLI panels, LLM prompts, Arena reports and docstrings no longer describe these as Boltzmann-Gibbs/QRE, Nash equilibria, Helmholtz free energy or Ising spin-glass physics. **JSON output keys are unchanged** (for example `expected_nash_payoff`, `helmholtz_free_energy_F`, `coupled_ising_physics`); they are documented as legacy names in `docs/architecture.md`.
- README rewritten; `docs/index.md`, `docs/architecture.md`, `mkdocs.yml` and related docs aligned with it (research prototype, no OSINT/enterprise framing).
- Package metadata: the `osint` keyword was removed and the development status is now `4 - Beta`.
- `SECURITY.md` lists 1.5.x as the supported release line.

### Internal
- `engine/evaluator.py`, `engine/simulator.py` and `learn/autonomous_researcher.py` were split into the `who.engine.evaluation`, `who.engine.simulation` and `who.learn.research` packages. Every name importable from the original modules is still importable from them.
- Version-named test modules (`tests/test_v1_*.py`) were renamed after the features they cover.
- pytest config sets `asyncio_default_fixture_loop_scope = "function"` for pytest-asyncio.

### Deprecated
- The `who` console command (use `who-twin`); it prints a notice and will be removed in a future release.

### Fixed
- Source lifecycle: Windows backslashes are normalized in the POSIX path-traversal guard.

## [1.4.0] - 2026-12-07

### Added
- **Verified Account Linking Registry (`AccountRegistry` / `vault/linked_accounts.json`):** Register and manage verified target accounts across YouTube, Spotify, Blog/RSS, Substack, Medium, Instagram, X/Twitter, Reddit, LinkedIn, TikTok, GitHub, Dev.to, HackerNews, and GitLab under the strict Zero-Substitution identity gate (`who link-account`, `who accounts`, `CognitiveTwin.link_account`, `CognitiveTwin.list_accounts`, `CognitiveTwin.unlink_account`), including candidate promotion from `who hunt` and automatic linked-feed polling in `who monitor`.
- **Multi-Platform Provenance Source Adapters (`MultiPlatformAdapterHub`):**
  - **YouTube Adapter:** Channel Atom feed polling, WebVTT/SRT/`json3` rolling-caption deduplication, strict uploader/speaker attribution gate, and zero-FFmpeg metadata honesty.
  - **Spotify Adapter:** Public playlist embed/oEmbed ingestion plus official `StreamingHistory*.json` / `endsong_*.json` (`msPlayed < 30000` skip filter) and Exportify CSV/JSON/text ingestion isolated strictly in `vault/cultural_signals.json` with `source_id` & `account_id` provenance.
  - **Blog / RSS Adapter:** Automatic HTML `<link rel="alternate">` feed discovery, Substack/Medium feed transforms, and multi-author Zero-Substitution checks.
  - **Social Media Adapter:** Official user data-export ingestion for X/Twitter (`tweets.js`), Instagram (`posts_1.json`), LinkedIn (`Shares.csv`), TikTok (`user_data.json`), and public Reddit `.rss`/`.json` feeds with automatic PII redaction (`who sync-accounts`, `who harvest --export-path`).
- **Source Provenance Manifest & Rollback / Rebuild Propagation (`SourceLifecycleManager` / `vault/source_manifest.json`):** Track every raw corpus document and cultural signal by `source_id` and `account_id`, and propagate source/account revocation (`who sources`, `who revoke-source`, `CognitiveTwin.revoke_source`) across `raw_data/`, `cultural_signals.json`, `monitored_feed_history.json`, `learned_skills/`, `knowledge_graph.json`, `concept_network.json`, `character.json`, and `vault/chroma/` atomic vector replacement (or clean empty-profile purge when zero primary sources remain).

## [1.3.2] - 2026-12-06

### Fixed
- **Bundled `Target X` Demo Profile & Offline Oracle Citations:** Upgraded `profiles/target_x/raw_data/systems_doctrine.md` to first-person `authorship: self` provenance and bundled deterministic offline vector index metadata (`local_vector_index.json`, `vector_index_meta.json`), raising `who evaluate-profile --target "Target X"` from `42%` (`MISSING_INDEX`, `0/3` citations) to `CORPUS_AND_INDEX_VERIFIED` (`100%` citation validity, `0.0%` hallucination rate, `Recall@3 = 1.0`). Fixed `OfflineProvider` to recognize `[P1 | ...]` passage citations emitted by `Oracle.ask`.
- **MCP Server Multi-Turn Session Memory & JSON-RPC Error Handling:** `MCPServer` now caches `CognitiveTwin` instances per target with automatic vault-mtime invalidation so sequential `who_chat` turns retain `TwinChat.history`, and emits standard JSON-RPC `-32700` (`Parse error`) / `-32600` (`Invalid Request`) responses on malformed stdio payloads.
- **Docker & Neo4j Compose Alignment:** Installed `.[full]` drivers (`neo4j`, `chromadb`, `scholarly`, `yt-dlp`) in `Dockerfile`, bound `docker-compose.yml` Neo4j ports to `127.0.0.1`, and switched the Neo4j healthcheck from `wget` to `cypher-shell`.
- **Subprocess Test Isolation:** `tests/conftest.py` and `integration_tests/conftest.py` now export isolated `PROFILES_DIR` and clear all external provider API keys so subprocess tests cannot leak targets into workspace `profiles/`.

### Changed
- **Release, CI, Docs & Lint Pipelines:** Added automated GitHub Release creation (`softprops/action-gh-release@v2`) alongside PyPI Trusted Publishing in `release.yml`, added Python `3.13` to the Ubuntu/Windows CI matrix, added `docs.yml` (`mkdocs build --strict`), aligned `requirements.txt` with `pyproject.toml` core dependencies, and enforced repo-wide `ruff check` (`E`, `F`, `W`, `I`) with zero warnings across `src/`, `tests/`, `integration_tests/`, `examples/`, and `benchmarks/`.

## [1.3.1] - 2026-12-05

### Fixed
- **Anchored Speaker Attribution & Uninterrupted Quote Verification:** Replaced substring speaker checks with line-start anchored role parsing, isolated diarization metadata headers (`STRUCTURAL_HEADING`), and prevented `quote_verifier` from stitching quotes across interlocutor turns.
- **Vector Budget, Space Compatibility & Atomic Replace:** Enforced deterministic `<= 150` per-document chunk sampling *before* `get_embedding()`, persisted `vector_index_meta.json`, detected `INDEX_INCOMPATIBLE` dimension/model mismatches, and guaranteed atomic `replace=True` index writes.
- **Honest Profile Evaluation:** Rejected malformed index records (`INVALID_INDEX_RECORDS`), capped incompatible indexes, removed `RESEARCH_GRADE` verdict and `0.12` Brier floor, and added capability-specific verdicts and `Recall@3` / speaker-leak checks.
- **Natural Turkish `TwinChat` & Symmetric `1:1` Psychometrics:** Separated pure social turns from factual queries, detected ASCII/diacritic-free Turkish prompts, preserved dialogue turn boundaries vs. wrapped prose, added word-boundary manipulation matching, and calibrated psychometric indices with unweighted `Beta(1.5 + pos, 1.5 + opp)`.

## [1.3.0] - 2026-12-04

### Added & Fixed
- Strict speaker attribution gates, OSINT candidate quarantine, honest live-monitor timestamps/authorship metadata, and legacy third-party dossier exclusion.

## [1.2.1] - 2026-12-03

### Added
- Independent Turkish/English evaluation benchmark (`benchmarks/tr_en/v1`), live Neo4j 5.26 & ChromaDB storage contract workflows, and document/graph resource budgets.

## [1.2.0] - 2026-12-02

### Added
- Passage-level provenance tracking, 3-tier reproducible academic literature pooling, pre-generation evidence gates, and psychometric short-corpus `INSUFFICIENT_DATA` guards.

## [1.1.3] - 2026-11-30

### Added & Fixed
- Fail-closed profile slug collision protection, interlocutor/author isolation, Neo4j target scoping, and PyPI Trusted Publishing.

## [1.0.0] - 2026-11-24

### Added
- Initial stable release of `who??`: Python Agent SDK, 7-tool JSON-RPC 2.0 MCP Server, multi-provider LLM support (Claude, OpenAI, Gemini, Ollama, Offline), Boltzmann-Gibbs scenario simulator, and psycholinguistic vault pipeline.
