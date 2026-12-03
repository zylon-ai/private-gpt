# Changelog

## [1.1.0](https://github.com/zylon-ai/private-gpt/compare/v1.0.1...v1.1.0) (2026-12-03)


### ⚠ BREAKING CHANGES

* **observability:** configure Phoenix/Opik with observability.exporters (or PGPT_OBSERVABILITY_EXPORTERS_<ID>_*) and mode: otel.

### Features

* add code execution ui ([#2289](https://github.com/zylon-ai/private-gpt/issues/2289)) ([bfd2633](https://github.com/zylon-ai/private-gpt/commit/bfd2633d89468d9038abd2079474d80c2c466c8e))
* add compatibility with skill creator ([#2342](https://github.com/zylon-ai/private-gpt/issues/2342)) ([cdf4d33](https://github.com/zylon-ai/private-gpt/commit/cdf4d332dfb44de4736f26014501e45f9309e2dc))
* add db2 native connection ([#2292](https://github.com/zylon-ai/private-gpt/issues/2292)) ([0426d91](https://github.com/zylon-ai/private-gpt/commit/0426d91ba13b9b74af494059bfce5fd0fd9e1ea7))
* add new health check ([23bcf16](https://github.com/zylon-ai/private-gpt/commit/23bcf16876efcf1f6a101159038acfbdb9db6b4f))
* add reader overrides ([#2317](https://github.com/zylon-ai/private-gpt/issues/2317)) ([5219fc6](https://github.com/zylon-ai/private-gpt/commit/5219fc65754e28d2f9860eaaa8459395a6fb8d61))
* add validation skill endpoint + skill prompt ([#2272](https://github.com/zylon-ai/private-gpt/issues/2272)) ([42a6c04](https://github.com/zylon-ai/private-gpt/commit/42a6c047d0c63ae862bf4981d1adf9d359df646b))
* add websearch in a sandbox ([#2300](https://github.com/zylon-ai/private-gpt/issues/2300)) ([576589b](https://github.com/zylon-ai/private-gpt/commit/576589bdc5970813d60d3dd3295a6d6c9d5f8e8f))
* ai docs ([#2330](https://github.com/zylon-ai/private-gpt/issues/2330)) ([f9e32c5](https://github.com/zylon-ai/private-gpt/commit/f9e32c50354571b3eb3916faa59c56fa4ba13586))
* allow to attach files as Anthropic does ([#2265](https://github.com/zylon-ai/private-gpt/issues/2265)) ([4cca7d0](https://github.com/zylon-ai/private-gpt/commit/4cca7d0b97007f720d62c32d8ccce350f54a64e3))
* anthropic server tool results ([#2319](https://github.com/zylon-ai/private-gpt/issues/2319)) ([a17ce76](https://github.com/zylon-ai/private-gpt/commit/a17ce76fc833bb5d064c97d8c92cf509f4c5b59e))
* bump mcp to 2.0 ([#2320](https://github.com/zylon-ai/private-gpt/issues/2320)) ([94710b9](https://github.com/zylon-ai/private-gpt/commit/94710b9272b70d5e78c9cba3a17351c10511f628))
* **chat:** describe images embedded in attached documents ([#2418](https://github.com/zylon-ai/private-gpt/issues/2418)) ([ff410fe](https://github.com/zylon-ai/private-gpt/commit/ff410fed574b8b2eab4e2f4c53d99e7065e5cdef))
* code execution v2 ([#2278](https://github.com/zylon-ai/private-gpt/issues/2278)) ([f2cffd1](https://github.com/zylon-ai/private-gpt/commit/f2cffd1ab93be08175c19613cd65e90d64130b38))
* code execution v4 ([#2295](https://github.com/zylon-ai/private-gpt/issues/2295)) ([21d42fd](https://github.com/zylon-ai/private-gpt/commit/21d42fd97aface1854ef8a4c1d7b1c8d7f9a9f6f))
* **code-execution:** clean and bound bash/view output before it reaches the model ([#2415](https://github.com/zylon-ai/private-gpt/issues/2415)) ([e0e13f3](https://github.com/zylon-ai/private-gpt/commit/e0e13f30aeaf2c182ddf18b3bbb9ebd33eb52261))
* control docs parser ([#2273](https://github.com/zylon-ai/private-gpt/issues/2273)) ([78a1e8b](https://github.com/zylon-ai/private-gpt/commit/78a1e8b9f64a1c2b2dc5223f800519a62cf0d8a6))
* database query history ([#2375](https://github.com/zylon-ai/private-gpt/issues/2375)) ([84a0e4e](https://github.com/zylon-ai/private-gpt/commit/84a0e4e475bfdf167cfeb11aaf2df7a2a6b328d1))
* fix erros when you add a invalid document ([#2373](https://github.com/zylon-ai/private-gpt/issues/2373)) ([db3032e](https://github.com/zylon-ai/private-gpt/commit/db3032e6f4757780dce568641c3e6cb21ebecb21))
* improve docs pipeline ([#2332](https://github.com/zylon-ai/private-gpt/issues/2332)) ([d8d8f05](https://github.com/zylon-ai/private-gpt/commit/d8d8f05ca9e7662f9031a02814234aa974287539))
* improve web search ([#2274](https://github.com/zylon-ai/private-gpt/issues/2274)) ([5d60141](https://github.com/zylon-ai/private-gpt/commit/5d60141f08f9f4a274915c5149049aa832b4d8de))
* land attachments in the sandbox and let the backend write to the agent workspace ([#2404](https://github.com/zylon-ai/private-gpt/issues/2404)) ([4d7f36e](https://github.com/zylon-ai/private-gpt/commit/4d7f36e53d46c51acdf74edc934235ac7cdb5e64))
* **observability:** vendor-neutral OpenTelemetry tracing ([#2417](https://github.com/zylon-ai/private-gpt/issues/2417)) ([0f6a2de](https://github.com/zylon-ai/private-gpt/commit/0f6a2de226374a7ccc7ac5e739054be8da9929d9))
* refresh mcp ([#2338](https://github.com/zylon-ai/private-gpt/issues/2338)) ([53ec2ad](https://github.com/zylon-ai/private-gpt/commit/53ec2ad3e704f1ff9ea47198937d463b42fbe639))
* remove transformation for markdown format ([#2363](https://github.com/zylon-ai/private-gpt/issues/2363)) ([de8be4a](https://github.com/zylon-ai/private-gpt/commit/de8be4a59cb857acdb20478e319c782c8bdbb21c))
* resumable chat worker + tool worker + async tokenizer ([#2298](https://github.com/zylon-ai/private-gpt/issues/2298)) ([cd8ca22](https://github.com/zylon-ai/private-gpt/commit/cd8ca2214ac832162a3ee9b91fb2f87b49a75c09))
* **web-search:** add Parallel search provider ([#2470](https://github.com/zylon-ai/private-gpt/issues/2470)) ([3e2585d](https://github.com/zylon-ai/private-gpt/commit/3e2585dfec6b0a6154142a9acd3958457adc9a5d))


### Bug Fixes

* artifact name search ([#2431](https://github.com/zylon-ai/private-gpt/issues/2431)) ([567ba14](https://github.com/zylon-ai/private-gpt/commit/567ba14765a5e17f743c77ad29536559009258da))
* async_playwright for test ([5d60141](https://github.com/zylon-ai/private-gpt/commit/5d60141f08f9f4a274915c5149049aa832b4d8de))
* **auth:** replace assert with explicit check in authenticated dependency ([#2398](https://github.com/zylon-ai/private-gpt/issues/2398)) ([3cefd53](https://github.com/zylon-ai/private-gpt/commit/3cefd532cb6cccf65065af5e873c44bdca71e4d4))
* avoid duplicating deltas ([#2321](https://github.com/zylon-ai/private-gpt/issues/2321)) ([b6be07c](https://github.com/zylon-ai/private-gpt/commit/b6be07c2aef58e0a7cade77dfbfdca1331c2e16c))
* change sql prompt ([#2313](https://github.com/zylon-ai/private-gpt/issues/2313)) ([ae31dc1](https://github.com/zylon-ai/private-gpt/commit/ae31dc1db9fc375ad1750ce9a018a483766db148))
* chat engine ([21d42fd](https://github.com/zylon-ai/private-gpt/commit/21d42fd97aface1854ef8a4c1d7b1c8d7f9a9f6f))
* chat engine ([cd8ca22](https://github.com/zylon-ai/private-gpt/commit/cd8ca2214ac832162a3ee9b91fb2f87b49a75c09))
* **chat:** break tool-call loops by changing how history is shown to the LLM ([#2471](https://github.com/zylon-ai/private-gpt/issues/2471)) ([2373cc7](https://github.com/zylon-ai/private-gpt/commit/2373cc7b912019c9b8fdb8907b2c256799b2adcb))
* **chat:** Claude Code/OpenCode correctness and /v1/messages latency (prefix cache 48→95%, overhead 2.7→0.3 s) ([#2400](https://github.com/zylon-ai/private-gpt/issues/2400)) ([463d396](https://github.com/zylon-ai/private-gpt/commit/463d396ef0afa6f6394a601c9ead98e2f9f0a4f8))
* **chat:** keep structured blocks of server tool results in history ([#2456](https://github.com/zylon-ai/private-gpt/issues/2456)) ([fab986f](https://github.com/zylon-ai/private-gpt/commit/fab986f54d41ac155661176a6b1b69907811fef9))
* **chat:** report the model that answered instead of private-gpt ([#2507](https://github.com/zylon-ai/private-gpt/issues/2507)) ([80be96c](https://github.com/zylon-ai/private-gpt/commit/80be96c32428589979426c3fc9322275777f7c03))
* **chat:** stop long chats from stalling the chat worker during condensation ([#2407](https://github.com/zylon-ai/private-gpt/issues/2407)) ([6aa4fa3](https://github.com/zylon-ai/private-gpt/commit/6aa4fa3fef55867c02f0e9d282edef4e3b25688c))
* **ci:** reserve latest image tags for main ([16d9071](https://github.com/zylon-ai/private-gpt/commit/16d907133081fb23f377c52b91a87862806d16ce))
* **citations:** keep text after an unclosed bracket ([#2414](https://github.com/zylon-ai/private-gpt/issues/2414)) ([41d75d4](https://github.com/zylon-ai/private-gpt/commit/41d75d4dc896e6a9affac26680a21907870e3668))
* clarify the system-message misuse error ([#2379](https://github.com/zylon-ai/private-gpt/issues/2379)) ([395bcf2](https://github.com/zylon-ai/private-gpt/commit/395bcf27e59f5b1c91630844c14cc009ae4e36c4))
* context stack ([#2323](https://github.com/zylon-ai/private-gpt/issues/2323)) ([0216db9](https://github.com/zylon-ai/private-gpt/commit/0216db9f4adfc21ddbf54fdae21bd3f610a5472f))
* CVE-2026-44209 security vulnerability ([#2283](https://github.com/zylon-ai/private-gpt/issues/2283)) ([4641db3](https://github.com/zylon-ai/private-gpt/commit/4641db358c9655ecf0e345be9350e5533f5c6950))
* extended thinking ([#2333](https://github.com/zylon-ai/private-gpt/issues/2333)) ([e4344ae](https://github.com/zylon-ai/private-gpt/commit/e4344ae741d1f4ddcceb2ea1465321486216bf0f))
* **files:** download files whose names are not ASCII ([#2426](https://github.com/zylon-ai/private-gpt/issues/2426)) ([5f8aca6](https://github.com/zylon-ai/private-gpt/commit/5f8aca68a11d6eb27cdef19cda03a64773e9d3ad))
* **files:** list local storage keys with POSIX separators on Windows ([#2452](https://github.com/zylon-ai/private-gpt/issues/2452)) ([07104ae](https://github.com/zylon-ai/private-gpt/commit/07104aea19d9e2b189c1114e57e598674b67d97f))
* fix deps ([21d42fd](https://github.com/zylon-ai/private-gpt/commit/21d42fd97aface1854ef8a4c1d7b1c8d7f9a9f6f))
* fix deps ([cd8ca22](https://github.com/zylon-ai/private-gpt/commit/cd8ca2214ac832162a3ee9b91fb2f87b49a75c09))
* improve perf ([#2322](https://github.com/zylon-ai/private-gpt/issues/2322)) ([e534667](https://github.com/zylon-ai/private-gpt/commit/e534667c98a9c67736c2392fe94b6da31cc90be6))
* **ingest:** detect Office packages that sniff as zip ([#2490](https://github.com/zylon-ai/private-gpt/issues/2490)) ([914c533](https://github.com/zylon-ai/private-gpt/commit/914c533a594b592b8796a9bb1939924c4dbc6eed))
* **ingest:** keep code and snake_case words intact when sanitizing markdown ([#2425](https://github.com/zylon-ai/private-gpt/issues/2425)) ([44fa659](https://github.com/zylon-ai/private-gpt/commit/44fa6598a10f2c29cd5d8745bf29cc04b75cb3ad))
* **ingest:** keep the content of blockquotes when parsing markdown ([#2448](https://github.com/zylon-ai/private-gpt/issues/2448)) ([69556ed](https://github.com/zylon-ai/private-gpt/commit/69556ede12f24e3285da0b6f54862c13b425243b))
* **ingest:** require whitespace after a list marker when normalizing markdown ([#2467](https://github.com/zylon-ai/private-gpt/issues/2467)) ([e204707](https://github.com/zylon-ai/private-gpt/commit/e204707e3a261f653c838e784bf6eb33148bcff1))
* **install:** boot core-only installs and pin release dependencies ([#2462](https://github.com/zylon-ai/private-gpt/issues/2462)) ([cfbd09b](https://github.com/zylon-ai/private-gpt/commit/cfbd09b45a513d48e6181a243eaa6bbbda1ae9b6))
* isolate release version lines and forward-port fixes ([#2469](https://github.com/zylon-ai/private-gpt/issues/2469)) ([18682ed](https://github.com/zylon-ai/private-gpt/commit/18682ede5556dd624d5b4910961adcab8799e3d4))
* keep model download lock PID when acquisition fails ([#2362](https://github.com/zylon-ai/private-gpt/issues/2362)) ([9e9ba08](https://github.com/zylon-ai/private-gpt/commit/9e9ba08bbc9f86b807d5f488de78adfde93ddc0b))
* **llm:** honor temperature 0 for openailike models ([#2442](https://github.com/zylon-ai/private-gpt/issues/2442)) ([3f26feb](https://github.com/zylon-ai/private-gpt/commit/3f26feb2b366bb2bbfded21a31e52814653b7424))
* local resource in sql biulder when code execution is enabled ([#2365](https://github.com/zylon-ai/private-gpt/issues/2365)) ([60b3fce](https://github.com/zylon-ai/private-gpt/commit/60b3fce7e1d0b96044b7544a552a8a9e859ba51b))
* loop ([21d42fd](https://github.com/zylon-ai/private-gpt/commit/21d42fd97aface1854ef8a4c1d7b1c8d7f9a9f6f))
* loop ([cd8ca22](https://github.com/zylon-ai/private-gpt/commit/cd8ca2214ac832162a3ee9b91fb2f87b49a75c09))
* match accented file names in either Unicode form across sandbox tools ([#2439](https://github.com/zylon-ai/private-gpt/issues/2439)) ([42ce052](https://github.com/zylon-ai/private-gpt/commit/42ce052278eff7af28232396ebdcbfcf35297f0d))
* mcp oauth error ([#2325](https://github.com/zylon-ai/private-gpt/issues/2325)) ([f672481](https://github.com/zylon-ai/private-gpt/commit/f672481277eebc7e4d6409f5557c81f415dabc65))
* **mcp:** emit original tool names as display metadata ([#2408](https://github.com/zylon-ai/private-gpt/issues/2408)) ([4a5cb68](https://github.com/zylon-ai/private-gpt/commit/4a5cb6863a13de1ae6176659b45efc5c925b11b7))
* mypy ([21d42fd](https://github.com/zylon-ai/private-gpt/commit/21d42fd97aface1854ef8a4c1d7b1c8d7f9a9f6f))
* mypy ([cd8ca22](https://github.com/zylon-ai/private-gpt/commit/cd8ca2214ac832162a3ee9b91fb2f87b49a75c09))
* mypy ([5d60141](https://github.com/zylon-ai/private-gpt/commit/5d60141f08f9f4a274915c5149049aa832b4d8de))
* openai compatibility ([#2340](https://github.com/zylon-ai/private-gpt/issues/2340)) ([7d9081b](https://github.com/zylon-ai/private-gpt/commit/7d9081b12d81d477928b84a95cd5778d86be3891))
* point update-openapi-spec make target at the actual script path ([#2393](https://github.com/zylon-ai/private-gpt/issues/2393)) ([5f2547a](https://github.com/zylon-ai/private-gpt/commit/5f2547a6e4f44656e925700ac33410ccb0d9a284))
* prepare stable version ([#2318](https://github.com/zylon-ai/private-gpt/issues/2318)) ([e7b579e](https://github.com/zylon-ai/private-gpt/commit/e7b579e3e3bb8d806a68ae0ba42601a7ed7587c0))
* random bugs ([#2301](https://github.com/zylon-ai/private-gpt/issues/2301)) ([091d5f7](https://github.com/zylon-ai/private-gpt/commit/091d5f7020bf5612190c4b3220935918dee83f7b))
* random bugs v3 ([#2307](https://github.com/zylon-ai/private-gpt/issues/2307)) ([cdf0b35](https://github.com/zylon-ai/private-gpt/commit/cdf0b35b77a04d5875012255155d4f075a454221))
* **readers:** keep CSV cells and columns as written ([#2421](https://github.com/zylon-ai/private-gpt/issues/2421)) ([2ba4778](https://github.com/zylon-ai/private-gpt/commit/2ba47784e12d40d7594e6965645fd934c8372343))
* **readers:** keep numeric-looking table cells as text when nodes are reloaded ([#2445](https://github.com/zylon-ai/private-gpt/issues/2445)) ([ef32cb8](https://github.com/zylon-ai/private-gpt/commit/ef32cb847c88a75ad636e0956c156478671e1485))
* **readers:** keep the text of namespaced HTML tags such as inline XBRL figures ([#2423](https://github.com/zylon-ai/private-gpt/issues/2423)) ([b5c5ac0](https://github.com/zylon-ai/private-gpt/commit/b5c5ac0370ad0608de78a5e9c74e89eebec74709))
* **readers:** read every part of an email, however deeply nested ([#2424](https://github.com/zylon-ai/private-gpt/issues/2424)) ([8f6b07f](https://github.com/zylon-ai/private-gpt/commit/8f6b07f839887c38b75d298c8a79decaf2e43bd0))
* **readers:** read Windows-1252 and UTF-16 text files ([#2422](https://github.com/zylon-ai/private-gpt/issues/2422)) ([d3fb326](https://github.com/zylon-ai/private-gpt/commit/d3fb326aa125a77aae261bc60a7f4704a0417d87))
* refactor ([21d42fd](https://github.com/zylon-ai/private-gpt/commit/21d42fd97aface1854ef8a4c1d7b1c8d7f9a9f6f))
* refactor ([cd8ca22](https://github.com/zylon-ai/private-gpt/commit/cd8ca2214ac832162a3ee9b91fb2f87b49a75c09))
* refresh flag exception ([#2341](https://github.com/zylon-ai/private-gpt/issues/2341)) ([ab89a0d](https://github.com/zylon-ai/private-gpt/commit/ab89a0d67bf6a30481081bdc7c487b484d82f91b))
* reject invalid skill metadata ([#2374](https://github.com/zylon-ai/private-gpt/issues/2374)) ([65b9b2b](https://github.com/zylon-ai/private-gpt/commit/65b9b2b6b880a607ebf53cf4f2ac023ff9f5a0e0))
* remove parent chat job ([21d42fd](https://github.com/zylon-ai/private-gpt/commit/21d42fd97aface1854ef8a4c1d7b1c8d7f9a9f6f))
* remove parent chat job ([cd8ca22](https://github.com/zylon-ai/private-gpt/commit/cd8ca2214ac832162a3ee9b91fb2f87b49a75c09))
* remove pub sub ([#2328](https://github.com/zylon-ai/private-gpt/issues/2328)) ([4269d7e](https://github.com/zylon-ai/private-gpt/commit/4269d7e04b20b00f4ef76a71c8e23bf818a63011))
* remove tool result ([#2327](https://github.com/zylon-ai/private-gpt/issues/2327)) ([a5c6d24](https://github.com/zylon-ai/private-gpt/commit/a5c6d241b27f9b66ab18d91b07d23f76b978befd))
* revert usleess changes ([21d42fd](https://github.com/zylon-ai/private-gpt/commit/21d42fd97aface1854ef8a4c1d7b1c8d7f9a9f6f))
* revert usleess changes ([cd8ca22](https://github.com/zylon-ai/private-gpt/commit/cd8ca2214ac832162a3ee9b91fb2f87b49a75c09))
* serialize access to the embedded Qdrant client ([#2394](https://github.com/zylon-ai/private-gpt/issues/2394)) ([42398f8](https://github.com/zylon-ai/private-gpt/commit/42398f8e076369d91887a7f78f9577054fc248c8)), closes [#2392](https://github.com/zylon-ai/private-gpt/issues/2392)
* **settings:** wire HTTPS_PROXY to the proxy.https_proxy field ([#2432](https://github.com/zylon-ai/private-gpt/issues/2432)) ([9d37a13](https://github.com/zylon-ai/private-gpt/commit/9d37a133f1d50e9b10ed527ce198ffd7ded1af70))
* split celery task in two (parser & store), and reuse in the attach documents ([#2326](https://github.com/zylon-ai/private-gpt/issues/2326)) ([3acd63d](https://github.com/zylon-ai/private-gpt/commit/3acd63d4b5011b0bff6ffe2df4f30d9a028335ba))
* support Windows model download locking ([#2352](https://github.com/zylon-ai/private-gpt/issues/2352)) ([f31b550](https://github.com/zylon-ai/private-gpt/commit/f31b550ab63aac0b7b454e7f553dd87869c9d696))
* tabular sandbox ([#2359](https://github.com/zylon-ai/private-gpt/issues/2359)) ([0658140](https://github.com/zylon-ai/private-gpt/commit/065814007608a95a6160102c370f6ea52ba290d6))
* **tabular:** force-close sandbox after analysis to avoid leaks ([#2357](https://github.com/zylon-ai/private-gpt/issues/2357)) ([39b3a79](https://github.com/zylon-ai/private-gpt/commit/39b3a79b3cc21f0a7a025323e7df667d2f7f1935))
* **tldr:** never leave a condensation block open on the client ([#2387](https://github.com/zylon-ai/private-gpt/issues/2387)) ([4d88c7f](https://github.com/zylon-ai/private-gpt/commit/4d88c7f1f0dea7d84955c5dafaf2f6e1d1d4223f))
* **tools:** bound tree expansion by the tightest applicable token limit ([#2464](https://github.com/zylon-ai/private-gpt/issues/2464)) ([ed63f3b](https://github.com/zylon-ai/private-gpt/commit/ed63f3b8f5ea7edf9fa3eedf2835817325ca50f0))
* **tools:** check {name, artifact_id} refs in knowledge_search and tabular analysis ([#2412](https://github.com/zylon-ai/private-gpt/issues/2412)) ([cba9ba0](https://github.com/zylon-ai/private-gpt/commit/cba9ba0b3cae6e8b36929c8db0033e474acf7eb9))
* **ui:** let users delete files they upload to a code execution session ([#2461](https://github.com/zylon-ai/private-gpt/issues/2461)) ([a8bb61c](https://github.com/zylon-ai/private-gpt/commit/a8bb61cdbe0d9a8d5cf83a3a49b0aaec44927a49))
* update fern & resolve fern preview ([#2288](https://github.com/zylon-ai/private-gpt/issues/2288)) ([f3d24b5](https://github.com/zylon-ai/private-gpt/commit/f3d24b54138360429ee637ee9645e1eb957b0992))
* use ARQ liveness and recover stale chat jobs ([23bcf16](https://github.com/zylon-ai/private-gpt/commit/23bcf16876efcf1f6a101159038acfbdb9db6b4f))
* worker health ([#2358](https://github.com/zylon-ai/private-gpt/issues/2358)) ([23bcf16](https://github.com/zylon-ai/private-gpt/commit/23bcf16876efcf1f6a101159038acfbdb9db6b4f))


### Performance Improvements

* **citations:** skip plain text between citation markers while streaming ([#2451](https://github.com/zylon-ai/private-gpt/issues/2451)) ([6bb62ed](https://github.com/zylon-ai/private-gpt/commit/6bb62ed7f2a85c427b4405860553e2240ae30160))
* **ingest:** count node tokens in batches instead of one call per node ([#2409](https://github.com/zylon-ai/private-gpt/issues/2409)) ([5c9ebed](https://github.com/zylon-ai/private-gpt/commit/5c9ebedf22bddd2f9da7b3125259992b7e0d89d2))

## [1.0.1](https://github.com/zylon-ai/private-gpt/compare/v1.0.0...v1.0.1) (2026-06-16)


### Bug Fixes

* add missing docker database deps ([#2264](https://github.com/zylon-ai/private-gpt/issues/2264)) ([4302bd6](https://github.com/zylon-ai/private-gpt/commit/4302bd629a4ca5fcee23e9064a0448cd110eb523))
* ensure that the publisher is ready to publish new messages ([#2266](https://github.com/zylon-ai/private-gpt/issues/2266)) ([4c0c500](https://github.com/zylon-ai/private-gpt/commit/4c0c500bbd34a06feedb52e1d267d9b7b918554b))
* make embedding API key optional for local OpenAI-compatible engines ([#2261](https://github.com/zylon-ai/private-gpt/issues/2261)) ([c120a90](https://github.com/zylon-ai/private-gpt/commit/c120a90603f78bb28b19f758a9ba4b40c37480ff)), closes [#2260](https://github.com/zylon-ai/private-gpt/issues/2260)
* use PGPT_HOME for local data, caches, and cleanup paths ([#2267](https://github.com/zylon-ai/private-gpt/issues/2267)) ([4021cf4](https://github.com/zylon-ai/private-gpt/commit/4021cf4e203d4c309f496a8fbf95271f6084834c))


### Performance Improvements

* **prompts:** use date-level current_date to preserve prompt-prefix caching ([#2271](https://github.com/zylon-ai/private-gpt/issues/2271)) ([a64f1c9](https://github.com/zylon-ai/private-gpt/commit/a64f1c9cf088af5d5047126c9099ea4d674cc70c))

## [1.0.0](https://github.com/zylon-ai/private-gpt/compare/v0.6.2...v1.0.0) (2026-06-03)


### ⚠ BREAKING CHANGES

* PrivateGPT revamp v1 ([#2230](https://github.com/zylon-ai/private-gpt/issues/2230))

### Features

* add markdown table renderer to the workbench ui ([#2255](https://github.com/zylon-ai/private-gpt/issues/2255)) ([d1ac2e2](https://github.com/zylon-ai/private-gpt/commit/d1ac2e29ad333a2d187fcbf45a00a30f6e1d63e6))
* add retry connection to ollama ([#2084](https://github.com/zylon-ai/private-gpt/issues/2084)) ([77461b9](https://github.com/zylon-ai/private-gpt/commit/77461b96cf2e18b88b592fff441206a49826db97))
* Adding MistralAI mode ([#2065](https://github.com/zylon-ai/private-gpt/issues/2065)) ([f9182b3](https://github.com/zylon-ai/private-gpt/commit/f9182b3a86d88af7c699b41b3a5f21401117acfc))
* change logo app ([#2254](https://github.com/zylon-ai/private-gpt/issues/2254)) ([f2e6685](https://github.com/zylon-ai/private-gpt/commit/f2e668595123426834e8c055d7ad4b8b8a0a77a9))
* PrivateGPT revamp v1 ([#2230](https://github.com/zylon-ai/private-gpt/issues/2230)) ([183cd03](https://github.com/zylon-ai/private-gpt/commit/183cd038570d7e3138e9286463c74b7c7fc50a2a))
* update llama-index + dependencies ([#2092](https://github.com/zylon-ai/private-gpt/issues/2092)) ([5851b02](https://github.com/zylon-ai/private-gpt/commit/5851b02378313f3dba315e0251cfd421af79dae6))


### Bug Fixes

* 503 when private gpt gets ollama service ([#2104](https://github.com/zylon-ai/private-gpt/issues/2104)) ([940bdd4](https://github.com/zylon-ai/private-gpt/commit/940bdd49af14d9c1e7fd4af54f12648b5fc1f9c0))
* Add default mode option to settings ([#2078](https://github.com/zylon-ai/private-gpt/issues/2078)) ([fa3c306](https://github.com/zylon-ai/private-gpt/commit/fa3c30661d2ab04634361e20e7819365e3dd351a))
* citation/thinking prompts ([#2257](https://github.com/zylon-ai/private-gpt/issues/2257)) ([c438ba1](https://github.com/zylon-ai/private-gpt/commit/c438ba183f7e7528321f28b97a08922bba811c4d))
* claude desktop after changes yesterday ([#2245](https://github.com/zylon-ai/private-gpt/issues/2245)) ([a6ab856](https://github.com/zylon-ai/private-gpt/commit/a6ab856c2b03fca4dfabdf20654d639f7d97b66d))
* code agents ([#2244](https://github.com/zylon-ai/private-gpt/issues/2244)) ([aa52621](https://github.com/zylon-ai/private-gpt/commit/aa5262154f1080052d87d7068152c057401830c0))
* CVE-2026-35030 security vulnerability ([#2232](https://github.com/zylon-ai/private-gpt/issues/2232)) ([27bd992](https://github.com/zylon-ai/private-gpt/commit/27bd9923874ec4ba30d5a18dfbd60af5ec3d3eb1))
* docker permissions ([#2059](https://github.com/zylon-ai/private-gpt/issues/2059)) ([8c12c68](https://github.com/zylon-ai/private-gpt/commit/8c12c6830b37851cccb3fea75faa820fce49284a))
* naming image and ollama-cpu ([#2056](https://github.com/zylon-ai/private-gpt/issues/2056)) ([89477ea](https://github.com/zylon-ai/private-gpt/commit/89477ea9d3a83181b0222b732a81c71db9edf142))
* Rectify ffmpy poetry config; update version from 0.3.2 to 0.4.0 ([#2062](https://github.com/zylon-ai/private-gpt/issues/2062)) ([7603b36](https://github.com/zylon-ai/private-gpt/commit/7603b3627d91aed1cce2e1ae407fec11ca1ad132))
* Sanitize null bytes before ingestion ([#2090](https://github.com/zylon-ai/private-gpt/issues/2090)) ([5fbb402](https://github.com/zylon-ai/private-gpt/commit/5fbb402477c41e09f56a3e5adc32f316341772bf))
* ui auth header ([#2242](https://github.com/zylon-ai/private-gpt/issues/2242)) ([3dbadc0](https://github.com/zylon-ai/private-gpt/commit/3dbadc0b328b7baad1b6991e8e29434a3846958d))
* update claude api spec ([#2246](https://github.com/zylon-ai/private-gpt/issues/2246)) ([feb11e4](https://github.com/zylon-ai/private-gpt/commit/feb11e45cb67ce5f9c2e9d39fdf84e8771cb7ed0))

## [0.6.2](https://github.com/zylon-ai/private-gpt/compare/v0.6.1...v0.6.2) (2024-08-08)


### Bug Fixes

* add numpy issue to troubleshooting ([#2048](https://github.com/zylon-ai/private-gpt/issues/2048)) ([4ca6d0c](https://github.com/zylon-ai/private-gpt/commit/4ca6d0cb556be7a598f7d3e3b00d2a29214ee1e8))
* auto-update version ([#2052](https://github.com/zylon-ai/private-gpt/issues/2052)) ([7fefe40](https://github.com/zylon-ai/private-gpt/commit/7fefe408b4267684c6e3c1a43c5dc2b73ec61fe4))
* publish image name ([#2043](https://github.com/zylon-ai/private-gpt/issues/2043)) ([b1acf9d](https://github.com/zylon-ai/private-gpt/commit/b1acf9dc2cbca2047cd0087f13254ff5cda6e570))
* update matplotlib to 3.9.1-post1 to fix win install ([b16abbe](https://github.com/zylon-ai/private-gpt/commit/b16abbefe49527ac038d235659854b98345d5387))

## [0.6.1](https://github.com/zylon-ai/private-gpt/compare/v0.6.0...v0.6.1) (2024-08-05)


### Bug Fixes

* add built image from DockerHub ([#2042](https://github.com/zylon-ai/private-gpt/issues/2042)) ([f09f6dd](https://github.com/zylon-ai/private-gpt/commit/f09f6dd2553077d4566dbe6b48a450e05c2f049e))
* Adding azopenai to model list ([#2035](https://github.com/zylon-ai/private-gpt/issues/2035)) ([1c665f7](https://github.com/zylon-ai/private-gpt/commit/1c665f7900658144f62814b51f6e3434a6d7377f))
* **deploy:** generate docker release when new version is released ([#2038](https://github.com/zylon-ai/private-gpt/issues/2038)) ([1d4c14d](https://github.com/zylon-ai/private-gpt/commit/1d4c14d7a3c383c874b323d934be01afbaca899e))
* **deploy:** improve Docker-Compose and quickstart on Docker ([#2037](https://github.com/zylon-ai/private-gpt/issues/2037)) ([dae0727](https://github.com/zylon-ai/private-gpt/commit/dae0727a1b4abd35d2b0851fe30e0a4ed67e0fbb))

## [0.6.0](https://github.com/zylon-ai/private-gpt/compare/v0.5.0...v0.6.0) (2024-08-02)


### Features

* bump dependencies ([#1987](https://github.com/zylon-ai/private-gpt/issues/1987)) ([b687dc8](https://github.com/zylon-ai/private-gpt/commit/b687dc852413404c52d26dcb94536351a63b169d))
* **docs:** add privategpt-ts sdk ([#1924](https://github.com/zylon-ai/private-gpt/issues/1924)) ([d13029a](https://github.com/zylon-ai/private-gpt/commit/d13029a046f6e19e8ee65bef3acd96365c738df2))
* **docs:** Fix setup docu ([#1926](https://github.com/zylon-ai/private-gpt/issues/1926)) ([067a5f1](https://github.com/zylon-ai/private-gpt/commit/067a5f144ca6e605c99d7dbe9ca7d8207ac8808d))
* **docs:** update doc for ipex-llm ([#1968](https://github.com/zylon-ai/private-gpt/issues/1968)) ([19a7c06](https://github.com/zylon-ai/private-gpt/commit/19a7c065ef7f42b37f289dd28ac945f7afc0e73a))
* **docs:** update documentation and fix preview-docs ([#2000](https://github.com/zylon-ai/private-gpt/issues/2000)) ([4523a30](https://github.com/zylon-ai/private-gpt/commit/4523a30c8f004aac7a7ae224671e2c45ec0cb973))
* **llm:** add progress bar when ollama is pulling models ([#2031](https://github.com/zylon-ai/private-gpt/issues/2031)) ([cf61bf7](https://github.com/zylon-ai/private-gpt/commit/cf61bf780f8d122e4057d002abf03563bb45614a))
* **llm:** autopull ollama models ([#2019](https://github.com/zylon-ai/private-gpt/issues/2019)) ([20bad17](https://github.com/zylon-ai/private-gpt/commit/20bad17c9857809158e689e9671402136c1e3d84))
* **llm:** Support for Google Gemini LLMs and Embeddings ([#1965](https://github.com/zylon-ai/private-gpt/issues/1965)) ([fc13368](https://github.com/zylon-ai/private-gpt/commit/fc13368bc72d1f4c27644677431420ed77731c03))
* make llama3.1 as default ([#2022](https://github.com/zylon-ai/private-gpt/issues/2022)) ([9027d69](https://github.com/zylon-ai/private-gpt/commit/9027d695c11fbb01e62424b855665de71d513417))
* prompt_style applied to all LLMs + extra LLM params. ([#1835](https://github.com/zylon-ai/private-gpt/issues/1835)) ([e21bf20](https://github.com/zylon-ai/private-gpt/commit/e21bf20c10938b24711d9f2c765997f44d7e02a9))
* **recipe:** add our first recipe  `Summarize` ([#2028](https://github.com/zylon-ai/private-gpt/issues/2028)) ([8119842](https://github.com/zylon-ai/private-gpt/commit/8119842ae6f1f5ecfaf42b06fa0d1ffec675def4))
* **vectordb:** Milvus vector db Integration ([#1996](https://github.com/zylon-ai/private-gpt/issues/1996)) ([43cc31f](https://github.com/zylon-ai/private-gpt/commit/43cc31f74015f8d8fcbf7a8ea7d7d9ecc66cf8c9))
* **vectorstore:** Add clickhouse support as vectore store ([#1883](https://github.com/zylon-ai/private-gpt/issues/1883)) ([2612928](https://github.com/zylon-ai/private-gpt/commit/26129288394c7483e6fc0496a11dc35679528cc1))


### Bug Fixes

* "no such group" error in Dockerfile, added docx2txt and cryptography deps ([#1841](https://github.com/zylon-ai/private-gpt/issues/1841)) ([947e737](https://github.com/zylon-ai/private-gpt/commit/947e737f300adf621d2261d527192f36f3387f8e))
* **config:** make tokenizer optional and include a troubleshooting doc ([#1998](https://github.com/zylon-ai/private-gpt/issues/1998)) ([01b7ccd](https://github.com/zylon-ai/private-gpt/commit/01b7ccd0648be032846647c9a184925d3682f612))
* **docs:** Fix concepts.mdx referencing to installation page ([#1779](https://github.com/zylon-ai/private-gpt/issues/1779)) ([dde0224](https://github.com/zylon-ai/private-gpt/commit/dde02245bcd51a7ede7b6789c82ae217cac53d92))
* **docs:** Update installation.mdx ([#1866](https://github.com/zylon-ai/private-gpt/issues/1866)) ([c1802e7](https://github.com/zylon-ai/private-gpt/commit/c1802e7cf0e56a2603213ec3b6a4af8fadb8a17a))
* ffmpy dependency ([#2020](https://github.com/zylon-ai/private-gpt/issues/2020)) ([dabf556](https://github.com/zylon-ai/private-gpt/commit/dabf556dae9cb00fe0262270e5138d982585682e))
* light mode ([#2025](https://github.com/zylon-ai/private-gpt/issues/2025)) ([1020cd5](https://github.com/zylon-ai/private-gpt/commit/1020cd53288af71a17882781f392512568f1b846))
* **LLM:** mistral ignoring assistant messages ([#1954](https://github.com/zylon-ai/private-gpt/issues/1954)) ([c7212ac](https://github.com/zylon-ai/private-gpt/commit/c7212ac7cc891f9e3c713cc206ae9807c5dfdeb6))
* **llm:** special tokens and leading space ([#1831](https://github.com/zylon-ai/private-gpt/issues/1831)) ([347be64](https://github.com/zylon-ai/private-gpt/commit/347be643f7929c56382a77c3f45f0867605e0e0a))
* make embedding_api_base match api_base when on docker ([#1859](https://github.com/zylon-ai/private-gpt/issues/1859)) ([2a432bf](https://github.com/zylon-ai/private-gpt/commit/2a432bf9c5582a94eb4052b1e80cabdb118d298e))
* nomic embeddings ([#2030](https://github.com/zylon-ai/private-gpt/issues/2030)) ([5465958](https://github.com/zylon-ai/private-gpt/commit/54659588b5b109a3dd17cca835e275240464d275))
* prevent to ingest local files (by default) ([#2010](https://github.com/zylon-ai/private-gpt/issues/2010)) ([e54a8fe](https://github.com/zylon-ai/private-gpt/commit/e54a8fe0433252808d0a60f6a08a43c9f5a42f3b))
* Replacing unsafe `eval()` with `json.loads()` ([#1890](https://github.com/zylon-ai/private-gpt/issues/1890)) ([9d0d614](https://github.com/zylon-ai/private-gpt/commit/9d0d614706581a8bfa57db45f62f84ab23d26f15))
* **settings:** enable cors by default so it will work when using ts sdk (spa) ([#1925](https://github.com/zylon-ai/private-gpt/issues/1925)) ([966af47](https://github.com/zylon-ai/private-gpt/commit/966af4771dbe5cf3fdf554b5fdf8f732407859c4))
* **ui:** gradio bug fixes ([#2021](https://github.com/zylon-ai/private-gpt/issues/2021)) ([d4375d0](https://github.com/zylon-ai/private-gpt/commit/d4375d078f18ba53562fd71651159f997fff865f))
* unify embedding models ([#2027](https://github.com/zylon-ai/private-gpt/issues/2027)) ([40638a1](https://github.com/zylon-ai/private-gpt/commit/40638a18a5713d60fec8fe52796dcce66d88258c))

## [0.5.0](https://github.com/zylon-ai/private-gpt/compare/v0.4.0...v0.5.0) (2024-04-02)


### Features

* **code:** improve concat of strings in ui ([#1785](https://github.com/zylon-ai/private-gpt/issues/1785)) ([bac818a](https://github.com/zylon-ai/private-gpt/commit/bac818add51b104cda925b8f1f7b51448e935ca1))
* **docker:** set default Docker to use Ollama ([#1812](https://github.com/zylon-ai/private-gpt/issues/1812)) ([f83abff](https://github.com/zylon-ai/private-gpt/commit/f83abff8bc955a6952c92cc7bcb8985fcec93afa))
* **docs:** Add guide Llama-CPP Linux AMD GPU support ([#1782](https://github.com/zylon-ai/private-gpt/issues/1782)) ([8a836e4](https://github.com/zylon-ai/private-gpt/commit/8a836e4651543f099c59e2bf497ab8c55a7cd2e5))
* **docs:** Feature/upgrade docs ([#1741](https://github.com/zylon-ai/private-gpt/issues/1741)) ([5725181](https://github.com/zylon-ai/private-gpt/commit/572518143ac46532382db70bed6f73b5082302c1))
* **docs:** upgrade fern ([#1596](https://github.com/zylon-ai/private-gpt/issues/1596)) ([84ad16a](https://github.com/zylon-ai/private-gpt/commit/84ad16af80191597a953248ce66e963180e8ddec))
* **ingest:** Created a faster ingestion mode - pipeline ([#1750](https://github.com/zylon-ai/private-gpt/issues/1750)) ([134fc54](https://github.com/zylon-ai/private-gpt/commit/134fc54d7d636be91680dc531f5cbe2c5892ac56))
* **llm - embed:** Add support for Azure OpenAI ([#1698](https://github.com/zylon-ai/private-gpt/issues/1698)) ([1efac6a](https://github.com/zylon-ai/private-gpt/commit/1efac6a3fe19e4d62325e2c2915cd84ea277f04f))
* **llm:** adds serveral settings for llamacpp and ollama ([#1703](https://github.com/zylon-ai/private-gpt/issues/1703)) ([02dc83e](https://github.com/zylon-ai/private-gpt/commit/02dc83e8e9f7ada181ff813f25051bbdff7b7c6b))
* **llm:** Ollama LLM-Embeddings decouple + longer keep_alive settings ([#1800](https://github.com/zylon-ai/private-gpt/issues/1800)) ([b3b0140](https://github.com/zylon-ai/private-gpt/commit/b3b0140e244e7a313bfaf4ef10eb0f7e4192710e))
* **llm:** Ollama timeout setting ([#1773](https://github.com/zylon-ai/private-gpt/issues/1773)) ([6f6c785](https://github.com/zylon-ai/private-gpt/commit/6f6c785dac2bbad37d0b67fda215784298514d39))
* **local:** tiktoken cache within repo for offline ([#1467](https://github.com/zylon-ai/private-gpt/issues/1467)) ([821bca3](https://github.com/zylon-ai/private-gpt/commit/821bca32e9ee7c909fd6488445ff6a04463bf91b))
* **nodestore:** add Postgres for the doc and index store ([#1706](https://github.com/zylon-ai/private-gpt/issues/1706)) ([68b3a34](https://github.com/zylon-ai/private-gpt/commit/68b3a34b032a08ca073a687d2058f926032495b3))
* **rag:** expose similarity_top_k and similarity_score to settings ([#1771](https://github.com/zylon-ai/private-gpt/issues/1771)) ([087cb0b](https://github.com/zylon-ai/private-gpt/commit/087cb0b7b74c3eb80f4f60b47b3a021c81272ae1))
* **RAG:** Introduce SentenceTransformer Reranker ([#1810](https://github.com/zylon-ai/private-gpt/issues/1810)) ([83adc12](https://github.com/zylon-ai/private-gpt/commit/83adc12a8ef0fa0c13a0dec084fa596445fc9075))
* **scripts:** Wipe qdrant and obtain db Stats command ([#1783](https://github.com/zylon-ai/private-gpt/issues/1783)) ([ea153fb](https://github.com/zylon-ai/private-gpt/commit/ea153fb92f1f61f64c0d04fff0048d4d00b6f8d0))
* **ui:** Add Model Information to ChatInterface label ([f0b174c](https://github.com/zylon-ai/private-gpt/commit/f0b174c097c2d5e52deae8ef88de30a0d9013a38))
* **ui:** add sources check to not repeat identical sources ([#1705](https://github.com/zylon-ai/private-gpt/issues/1705)) ([290b9fb](https://github.com/zylon-ai/private-gpt/commit/290b9fb084632216300e89bdadbfeb0380724b12))
* **UI:** Faster startup and document listing ([#1763](https://github.com/zylon-ai/private-gpt/issues/1763)) ([348df78](https://github.com/zylon-ai/private-gpt/commit/348df781b51606b2f9810bcd46f850e54192fd16))
* **ui:** maintain score order when curating sources ([#1643](https://github.com/zylon-ai/private-gpt/issues/1643)) ([410bf7a](https://github.com/zylon-ai/private-gpt/commit/410bf7a71f17e77c4aec723ab80c233b53765964))
* unify settings for vector and nodestore connections to PostgreSQL ([#1730](https://github.com/zylon-ai/private-gpt/issues/1730)) ([63de7e4](https://github.com/zylon-ai/private-gpt/commit/63de7e4930ac90dd87620225112a22ffcbbb31ee))
* wipe per storage type ([#1772](https://github.com/zylon-ai/private-gpt/issues/1772)) ([c2d6948](https://github.com/zylon-ai/private-gpt/commit/c2d694852b4696834962a42fde047b728722ad74))


### Bug Fixes

* **docs:** Minor documentation amendment ([#1739](https://github.com/zylon-ai/private-gpt/issues/1739)) ([258d02d](https://github.com/zylon-ai/private-gpt/commit/258d02d87c5cb81d6c3a6f06aa69339b670dffa9))
* Fixed docker-compose ([#1758](https://github.com/zylon-ai/private-gpt/issues/1758)) ([774e256](https://github.com/zylon-ai/private-gpt/commit/774e2560520dc31146561d09a2eb464c68593871))
* **ingest:** update script label ([#1770](https://github.com/zylon-ai/private-gpt/issues/1770)) ([7d2de5c](https://github.com/zylon-ai/private-gpt/commit/7d2de5c96fd42e339b26269b3155791311ef1d08))
* **settings:** set default tokenizer to avoid running make setup fail ([#1709](https://github.com/zylon-ai/private-gpt/issues/1709)) ([d17c34e](https://github.com/zylon-ai/private-gpt/commit/d17c34e81a84518086b93605b15032e2482377f7))

## [0.4.0](https://github.com/imartinez/privateGPT/compare/v0.3.0...v0.4.0) (2024-03-06)


### Features

* Upgrade to LlamaIndex to 0.10 ([#1663](https://github.com/imartinez/privateGPT/issues/1663)) ([45f0571](https://github.com/imartinez/privateGPT/commit/45f05711eb71ffccdedb26f37e680ced55795d44))
* **Vector:** support pgvector ([#1624](https://github.com/imartinez/privateGPT/issues/1624)) ([cd40e39](https://github.com/imartinez/privateGPT/commit/cd40e3982b780b548b9eea6438c759f1c22743a8))

## [0.3.0](https://github.com/imartinez/privateGPT/compare/v0.2.0...v0.3.0) (2024-02-16)


### Features

* add mistral + chatml prompts ([#1426](https://github.com/imartinez/privateGPT/issues/1426)) ([e326126](https://github.com/imartinez/privateGPT/commit/e326126d0d4cd7e46a79f080c442c86f6dd4d24b))
* Add stream information to generate SDKs ([#1569](https://github.com/imartinez/privateGPT/issues/1569)) ([24fae66](https://github.com/imartinez/privateGPT/commit/24fae660e6913aac6b52745fb2c2fe128ba2eb79))
* **API:** Ingest plain text ([#1417](https://github.com/imartinez/privateGPT/issues/1417)) ([6eeb95e](https://github.com/imartinez/privateGPT/commit/6eeb95ec7f17a618aaa47f5034ee5bccae02b667))
* **bulk-ingest:** Add --ignored Flag to Exclude Specific Files and Directories During Ingestion ([#1432](https://github.com/imartinez/privateGPT/issues/1432)) ([b178b51](https://github.com/imartinez/privateGPT/commit/b178b514519550e355baf0f4f3f6beb73dca7df2))
* **llm:** Add openailike llm mode ([#1447](https://github.com/imartinez/privateGPT/issues/1447)) ([2d27a9f](https://github.com/imartinez/privateGPT/commit/2d27a9f956d672cb1fe715cf0acdd35c37f378a5)), closes [#1424](https://github.com/imartinez/privateGPT/issues/1424)
* **llm:** Add support for Ollama LLM ([#1526](https://github.com/imartinez/privateGPT/issues/1526)) ([6bbec79](https://github.com/imartinez/privateGPT/commit/6bbec79583b7f28d9bea4b39c099ebef149db843))
* **settings:** Configurable context_window and tokenizer ([#1437](https://github.com/imartinez/privateGPT/issues/1437)) ([4780540](https://github.com/imartinez/privateGPT/commit/47805408703c23f0fd5cab52338142c1886b450b))
* **settings:** Update default model to TheBloke/Mistral-7B-Instruct-v0.2-GGUF ([#1415](https://github.com/imartinez/privateGPT/issues/1415)) ([8ec7cf4](https://github.com/imartinez/privateGPT/commit/8ec7cf49f40701a4f2156c48eb2fad9fe6220629))
* **ui:** make chat area stretch to fill the screen ([#1397](https://github.com/imartinez/privateGPT/issues/1397)) ([c71ae7c](https://github.com/imartinez/privateGPT/commit/c71ae7cee92463bbc5ea9c434eab9f99166e1363))
* **UI:** Select file to Query or Delete + Delete ALL ([#1612](https://github.com/imartinez/privateGPT/issues/1612)) ([aa13afd](https://github.com/imartinez/privateGPT/commit/aa13afde07122f2ddda3942f630e5cadc7e4e1ee))


### Bug Fixes

* Adding an LLM param to fix broken generator from llamacpp ([#1519](https://github.com/imartinez/privateGPT/issues/1519)) ([869233f](https://github.com/imartinez/privateGPT/commit/869233f0e4f03dc23e5fae43cf7cb55350afdee9))
* **deploy:** fix local and external dockerfiles ([fde2b94](https://github.com/imartinez/privateGPT/commit/fde2b942bc03688701ed563be6d7d597c75e4e4e))
* **docker:** docker broken copy ([#1419](https://github.com/imartinez/privateGPT/issues/1419)) ([059f358](https://github.com/imartinez/privateGPT/commit/059f35840adbc3fb93d847d6decf6da32d08670c))
* **docs:** Update quickstart doc and set version in pyproject.toml to 0.2.0 ([0a89d76](https://github.com/imartinez/privateGPT/commit/0a89d76cc5ed4371ffe8068858f23dfbb5e8cc37))
* minor bug in chat stream output - python error being serialized ([#1449](https://github.com/imartinez/privateGPT/issues/1449)) ([6191bcd](https://github.com/imartinez/privateGPT/commit/6191bcdbd6e92b6f4d5995967dc196c9348c5954))
* **settings:** correct yaml multiline string ([#1403](https://github.com/imartinez/privateGPT/issues/1403)) ([2564f8d](https://github.com/imartinez/privateGPT/commit/2564f8d2bb8c4332a6a0ab6d722a2ac15006b85f))
* **tests:** load the test settings only when running tests ([d3acd85](https://github.com/imartinez/privateGPT/commit/d3acd85fe34030f8cfd7daf50b30c534087bdf2b))
* **UI:** Updated ui.py. Frees up the CPU to not be bottlenecked. ([24fb80c](https://github.com/imartinez/privateGPT/commit/24fb80ca38f21910fe4fd81505d14960e9ed4faa))

## [0.2.0](https://github.com/imartinez/privateGPT/compare/v0.1.0...v0.2.0) (2023-12-10)


### Features

* **llm:** drop default_system_prompt ([#1385](https://github.com/imartinez/privateGPT/issues/1385)) ([a3ed14c](https://github.com/imartinez/privateGPT/commit/a3ed14c58f77351dbd5f8f2d7868d1642a44f017))
* **ui:** Allows User to Set System Prompt via "Additional Options" in Chat Interface ([#1353](https://github.com/imartinez/privateGPT/issues/1353)) ([145f3ec](https://github.com/imartinez/privateGPT/commit/145f3ec9f41c4def5abf4065a06fb0786e2d992a))

## [0.1.0](https://github.com/imartinez/privateGPT/compare/v0.0.2...v0.1.0) (2023-11-30)


### Features

* Disable Gradio Analytics ([#1165](https://github.com/imartinez/privateGPT/issues/1165)) ([6583dc8](https://github.com/imartinez/privateGPT/commit/6583dc84c082773443fc3973b1cdf8095fa3fec3))
* Drop loguru and use builtin `logging` ([#1133](https://github.com/imartinez/privateGPT/issues/1133)) ([64c5ae2](https://github.com/imartinez/privateGPT/commit/64c5ae214a9520151c9c2d52ece535867d799367))
* enable resume download for hf_hub_download ([#1249](https://github.com/imartinez/privateGPT/issues/1249)) ([4197ada](https://github.com/imartinez/privateGPT/commit/4197ada6267c822f32c1d7ba2be6e7ce145a3404))
* move torch and transformers to local group ([#1172](https://github.com/imartinez/privateGPT/issues/1172)) ([0d677e1](https://github.com/imartinez/privateGPT/commit/0d677e10b970aec222ec04837d0f08f1631b6d4a))
* Qdrant support ([#1228](https://github.com/imartinez/privateGPT/issues/1228)) ([03d1ae6](https://github.com/imartinez/privateGPT/commit/03d1ae6d70dffdd2411f0d4e92f65080fff5a6e2))


### Bug Fixes

* Docker and sagemaker setup ([#1118](https://github.com/imartinez/privateGPT/issues/1118)) ([895588b](https://github.com/imartinez/privateGPT/commit/895588b82a06c2bc71a9e22fb840c7f6442a3b5b))
* fix pytorch version to avoid wheel bug ([#1123](https://github.com/imartinez/privateGPT/issues/1123)) ([24cfddd](https://github.com/imartinez/privateGPT/commit/24cfddd60f74aadd2dade4c63f6012a2489938a1))
* Remove global state ([#1216](https://github.com/imartinez/privateGPT/issues/1216)) ([022bd71](https://github.com/imartinez/privateGPT/commit/022bd718e3dfc197027b1e24fb97e5525b186db4))
* sagemaker config and chat methods ([#1142](https://github.com/imartinez/privateGPT/issues/1142)) ([a517a58](https://github.com/imartinez/privateGPT/commit/a517a588c4927aa5c5c2a93e4f82a58f0599d251))
* typo in README.md ([#1091](https://github.com/imartinez/privateGPT/issues/1091)) ([ba23443](https://github.com/imartinez/privateGPT/commit/ba23443a70d323cd4f9a242b33fd9dce1bacd2db))
* Windows 11 failing to auto-delete tmp file ([#1260](https://github.com/imartinez/privateGPT/issues/1260)) ([0d52002](https://github.com/imartinez/privateGPT/commit/0d520026a3d5b08a9b8487be992d3095b21e710c))
* Windows permission error on ingest service tmp files ([#1280](https://github.com/imartinez/privateGPT/issues/1280)) ([f1cbff0](https://github.com/imartinez/privateGPT/commit/f1cbff0fb7059432d9e71473cbdd039032dab60d))

## [0.0.2](https://github.com/imartinez/privateGPT/compare/v0.0.1...v0.0.2) (2023-10-20)


### Bug Fixes

* chromadb max batch size ([#1087](https://github.com/imartinez/privateGPT/issues/1087)) ([f5a9bf4](https://github.com/imartinez/privateGPT/commit/f5a9bf4e374b2d4c76438cf8a97cccf222ec8e6f))

## 0.0.1 (2023-10-20)

### Miscellaneous Chores

* Initial version ([490d93f](https://github.com/imartinez/privateGPT/commit/490d93fdc1977443c92f6c42e57a1c585aa59430))
