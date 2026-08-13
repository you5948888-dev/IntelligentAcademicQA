# 基于大模型的智能学业问答系统的设计与实现

学生姓名：宋家佑

专业班级：人工智能 2022189

指导教师：杨阳森

# 摘要

随着高校教学管理数字化程度不断提高，培养方案、课程学分、毕业要求、学生手册等学业信息逐渐以电子文档形式沉淀。然而，传统关键词检索难以准确理解学生的自然语言问题，也难以对跨文档、跨专业的学业政策进行综合回答。针对上述问题，本文设计并实现了一套基于大模型的智能学业问答系统。系统以检索增强生成（Retrieval-Augmented Generation，RAG）为核心架构，构建本地知识库，将大语言模型的语义理解能力与校内学业文档的可靠内容结合起来，实现面向学生的智能问答、证据溯源和检索调试。

系统后端采用 FastAPI 框架实现服务接口，使用 Chroma 向量数据库存储文档向量，结合 BGE 中文嵌入模型与重排序模型提升语义检索效果。系统支持 PDF、Word、Excel、Markdown、TXT 等多种格式文档解析入库，并在问答流程中加入问题改写、多查询扩展、HyDE、混合检索、BM25 召回、重排序、分层缓存和来源聚合等策略。前端实现了类似 ChatGPT 的问答界面、左侧历史会话列表、独立调试页面以及可点击展开的溯源内容展示，能够在用户问答的同时实时观察检索过程。测试结果表明，系统能够较好回答培养方案、毕业要求、课程学分等学业问题，并能返回可核验的引用依据，具有一定应用价值。

关键词：智能问答；大语言模型；检索增强生成；向量数据库；学业咨询

# Abstract

With the continuous digitalization of university teaching management, academic information such as training programs, course credits, graduation requirements and student handbooks is increasingly stored in electronic documents. However, traditional keyword-based retrieval is not sufficient to understand students' natural language questions, nor can it effectively synthesize academic policies across documents and majors. To address these problems, this thesis designs and implements an intelligent academic question answering system based on large language models. The system adopts Retrieval-Augmented Generation (RAG) as the core architecture, builds a local knowledge base, and combines the semantic understanding ability of large language models with reliable academic documents to provide intelligent question answering, evidence tracing and retrieval debugging.

The backend is implemented with FastAPI, while Chroma is used as the vector database. The system integrates BGE Chinese embedding and reranking models to improve semantic retrieval. It supports document ingestion from PDF, Word, Excel, Markdown and TXT files. The question answering pipeline introduces query rewriting, multi-query expansion, HyDE, hybrid retrieval, BM25 recall, reranking, layered cache and source aggregation. The frontend provides a ChatGPT-like conversation page, a left-side conversation history list, an independent debugging page and clickable source tracing panels. Experimental results show that the system can answer academic questions about training programs, graduation requirements and credits with verifiable references, demonstrating practical value for student academic consultation.

Key words: intelligent question answering; large language model; RAG; vector database; academic consultation

# 目录

第1章 绪论

第2章 相关技术概述

第3章 系统需求分析

第4章 系统总体设计

第5章 系统详细设计与实现

第6章 系统测试与结果分析

第7章 总结与展望

参考文献

致谢

# 第1章 绪论

## 1.1 研究背景

高校学生在学习过程中经常需要查询培养方案、课程体系、毕业学分、毕业要求、学籍管理、考试规定等信息。这些信息通常分散在培养方案、学生手册、课程文档和学院通知中，文档格式不统一，内容更新周期不同，学生在查找时往往需要反复打开多个文件并手动比对。对于“人工智能和软件工程毕业要求有什么区别”“某专业毕业最低学分是多少”等问题，单纯依靠关键词搜索容易出现召回不全、上下文割裂和答案缺少依据等情况。

近年来，大语言模型在自然语言理解和生成方面表现突出，能够理解复杂问题并生成结构化回答。但通用大模型本身并不掌握特定学校、特定专业的内部资料，直接回答容易产生幻觉。检索增强生成技术通过先检索本地知识库，再将相关片段交给大模型生成答案，可以在提升回答准确性的同时保留引用依据。因此，面向高校学业咨询场景构建一套基于 RAG 的智能问答系统，具有较强的现实意义。

## 1.2 研究意义

本课题的意义主要体现在三个方面。第一，提升学生获取学业信息的效率。系统允许学生使用自然语言直接提问，减少在多个文档中人工查找和比对的成本。第二，提高回答的可信度。系统在生成答案时展示引用来源，用户可以点击溯源内容核对原文，降低大模型幻觉带来的风险。第三，增强系统可维护性和可调试性。项目将检索流程拆分为多个模块，并提供独立调试界面，便于观察召回片段、重排序结果和耗时情况，为后续优化提供依据。

## 1.3 国内外研究现状

智能问答系统早期主要依赖规则模板、关键词匹配和传统信息检索方法，适合处理固定范围的问题，但对自然语言表达变化和复杂推理问题适应性较弱。深度学习方法出现后，基于预训练语言模型的语义匹配和阅读理解技术显著提升了问答系统效果。近几年，大语言模型进一步增强了系统的语言理解、生成和归纳能力，RAG、Agent、工具调用等技术被广泛应用于企业知识库、政务咨询、教育问答等场景。

在教育领域，智能问答系统常用于课程答疑、教学资源检索、学习路径推荐和管理制度咨询。现有系统多数关注通用课程知识或在线教学问答，而针对高校培养方案、毕业要求、学分结构等本地化学业信息的系统相对较少。此类场景对答案准确性和可追溯性要求较高，因此需要结合本地文档、向量检索、重排序和溯源机制进行设计。

## 1.4 本文主要工作

本文围绕“基于大模型的智能学业问答系统”完成以下工作：一是分析高校学业问答场景需求，确定系统的功能目标和非功能目标；二是设计基于 RAG 的总体架构，包括文档解析入库、检索召回、重排序、答案生成、来源展示和调试分析；三是实现支持多格式文档的知识库构建流程，并将复杂的 retrieve 代码拆分为多个职责清晰的 Python 文件；四是实现类似 ChatGPT 的问答界面、历史会话自动命名、独立调试页面和可点击溯源功能；五是对系统进行功能测试和典型问题测试，分析系统效果与不足。

# 第2章 相关技术概述

## 2.1 大语言模型

大语言模型通常基于 Transformer 架构，通过大规模语料预训练获得语言理解和文本生成能力。在问答系统中，大模型能够理解用户意图、组织答案结构、进行一定程度的归纳和比较。但大模型的知识存在时效性和领域覆盖限制，在缺少外部知识约束时可能生成看似合理但事实错误的内容。因此，本文不直接依赖模型内部知识，而是将其作为答案生成器和语言理解器，与本地知识库共同工作。

## 2.2 检索增强生成

检索增强生成是一种将信息检索与文本生成结合的技术路线。系统首先根据用户问题从知识库中检索相关文档片段，再将片段作为上下文输入大语言模型，要求模型依据上下文生成答案。与直接问答相比，RAG 能够引入私有知识、降低幻觉、支持来源追踪，并便于随着文档更新而更新系统知识。本文系统采用 RAG 作为核心流程，并在基础向量检索之外加入多查询扩展、HyDE、BM25 和重排序等增强策略。

## 2.3 向量数据库与语义检索

语义检索首先将文本编码为向量，再通过向量相似度查找语义相关的内容。与关键词检索相比，语义检索能够识别同义表达和上下文含义，更适合自然语言问答场景。本文使用中文嵌入模型将学业文档片段转换为向量，并使用 Chroma 向量数据库进行持久化存储和相似度搜索。为了弥补向量检索对精确词的不足，系统同时引入 BM25 关键词召回，形成混合检索。

## 2.4 重排序技术

初始召回阶段通常追求覆盖率，可能返回一批相关度参差不齐的候选片段。重排序模型能够对“问题-文档片段”进行更精细的相关性评分，从候选结果中选出更适合生成答案的证据。本文使用 BGE reranker 对召回结果进行二次排序，并结合专业过滤、章节信息、去重和分数融合，使最终进入提示词的证据更加集中。

## 2.5 FastAPI 与前端交互

FastAPI 是一个轻量高效的 Python Web 框架，支持异步接口、类型校验和流式响应。本文系统使用 FastAPI 提供问答、上传、调试、历史会话和清空记录等接口。前端采用 HTML、CSS 和 JavaScript 实现交互界面，通过流式接口实时接收模型输出，并将检索调试信息同步展示在独立页面中。

# 第3章 系统需求分析

## 3.1 用户需求分析

系统主要面向高校学生、教师和教学管理人员。学生希望快速查询与自身专业相关的课程、学分、毕业要求和管理规定；教师和管理人员希望系统能够基于权威文档回答问题，并能查看回答依据；开发维护人员则需要观察检索流程，定位召回不准、证据缺失或回答偏差的问题。因此，系统既要提供简洁易用的问答入口，也要提供较细粒度的调试能力。

## 3.2 功能需求

根据项目目标，系统功能需求包括：文档上传与知识库构建、自然语言问答、历史会话管理、来源溯源、检索调试、缓存管理和异常降级。文档上传功能需要支持多种常见文档格式，并能将文档切分为适合检索的片段。问答功能需要支持流式输出和上下文对话。来源溯源功能需要展示命中文档标题、页码或章节、相关片段和分数。调试功能需要展示查询改写、召回片段、重排序结果和耗时信息。

## 3.3 非功能需求

系统非功能需求包括准确性、可解释性、响应速度、可维护性和易用性。准确性要求系统尽量依据本地文档回答，避免无依据推断。可解释性要求答案能够关联来源，用户可点击查看证据详情。响应速度要求常见问题在可接受时间内返回结果，因此系统需要缓存和检索参数控制。可维护性要求 retrieve 相关代码模块化拆分，避免单文件过长导致后续修改困难。易用性要求问答界面接近常见聊天产品，降低用户学习成本。

## 3.4 可行性分析

从技术可行性看，Python 生态中已有成熟的 FastAPI、LangChain、Chroma、文档解析和向量模型工具，可支撑系统实现。从数据可行性看，项目所需知识主要来自培养方案、学生手册等结构化或半结构化文档，适合切分入库。从经济可行性看，系统可使用本地向量模型和本地数据库运行，部署成本较低。从操作可行性看，用户通过浏览器即可访问问答页面，维护人员可通过调试页面观察运行过程。

# 第4章 系统总体设计

## 4.1 系统架构设计

系统采用前后端协同的分层架构。前端负责用户交互、会话展示、来源展开和调试信息呈现；后端负责接口服务、文档入库、检索流程、答案生成和缓存管理；数据层负责存储原始文档、向量索引、历史会话和运行缓存。整体流程为：用户提出问题，后端接收请求并进行问题改写和意图识别，检索模块从知识库召回候选片段，重排序模块筛选高质量证据，生成模块依据证据组织答案，最后将答案和溯源信息返回前端。

## 4.2 模块划分

系统主要模块包括：文档处理模块、检索模块、问答生成模块、前端交互模块、调试模块和缓存模块。文档处理模块负责多格式解析、文本清洗、切分和元数据生成。检索模块负责向量召回、关键词召回、比较类问题扩展、专业范围过滤和重排序。问答生成模块负责构造提示词、调用大模型和流式输出。前端交互模块负责聊天界面、历史会话和来源显示。调试模块负责实时展示检索过程。缓存模块用于减少重复检索和重复生成带来的开销。

## 4.3 数据流程设计

知识库构建阶段，系统读取上传文档，提取文本和表格内容，按章节或长度切分为片段，记录来源、页码、标题、专业等元数据，然后生成向量并写入 Chroma。问答阶段，系统先对用户问题进行预处理和必要的改写，再根据意图判断是否需要比较类查询或专业过滤。随后系统执行多路召回，并对候选文档去重、合并、重排序，选取若干片段进入答案生成。生成完成后，系统将答案、参考问题、来源编号和调试信息返回前端。

## 4.4 数据库与文件组织

本项目采用轻量化文件组织方式。向量数据由 Chroma 持久化保存；用户上传文档和解析缓存保存于项目目录；历史会话以缓存或本地文件形式维护；检索模块拆分到 retrieval 目录下，包含 pipeline、search、intent、query_expansion、formatting、constants、cache_manager 和 timing 等文件。这样的组织方式能够使核心流程清晰，便于定位问题和单独测试。

## 4.5 界面设计

问答界面参考 ChatGPT 的交互模式，左侧为会话列表和新建会话入口，右侧为消息流和输入框。用户提出问题后，系统以流式方式展示回答，并在回答下方展示可点击的来源卡片。调试界面与问答界面分离，主要面向开发者和维护人员，展示实时检索问题、召回片段、重排序结果、耗时统计和缓存命中情况。这样既保证普通用户界面简洁，也满足系统优化时的可观测性需求。

# 第5章 系统详细设计与实现

## 5.1 开发环境

系统主要使用 Python 语言开发，后端框架为 FastAPI，运行服务使用 Uvicorn。向量数据库采用 Chroma，嵌入模型采用 bge-base-zh-v1.5，重排序模型采用 bge-reranker-base。前端采用原生 HTML、CSS 与 JavaScript 实现，以减少额外框架依赖。开发环境中使用 Anaconda 管理 Python 依赖，便于隔离项目运行环境。

## 5.2 文档解析与知识库构建

文档解析是系统效果的基础。项目在 indexing 模块中实现多格式文档读取，支持 PDF、Word、Excel、Markdown 和 TXT 等文件。对于 Word 和 PDF 文档，系统提取正文段落；对于 Excel 文档，系统将表格行列内容转换为文本；对于 Markdown 和 TXT 文件，系统直接读取文本内容。解析完成后，系统进行清洗和切分，将长文档拆分为适合向量检索的片段，并保留文件名、页码、标题、专业名称等元数据。

为了提高后续溯源质量，系统在入库时尽量保留能够帮助用户定位原文的信息。例如培养方案文档中的专业名称、章节标题、毕业要求编号、课程类别等都可以作为元数据或片段内容的一部分。这样在回答“人工智能和软件工程毕业要求区别”时，系统不仅可以召回两个专业的相关片段，还可以在来源中展示具体文档内容。

## 5.3 检索流程实现

检索流程是本文系统的核心。用户问题进入系统后，pipeline 模块负责组织完整流程。首先系统根据历史对话和当前问题进行问题改写，避免上下文缺失。随后 intent 模块判断问题是否属于比较、学分、毕业要求、课程等常见类型。对于比较类问题，query_expansion 和 search 模块会构造多个候选查询，分别面向不同专业和不同表达方式进行召回。

search 模块负责具体的召回操作，包括向量检索、BM25 检索、专业范围过滤和候选结果合并。对于包含专业名称的问题，系统会尝试识别“人工智能”“软件工程”等专业实体，并在必要时构造带专业过滤条件的查询。候选结果返回后，系统进行去重、分数融合和重排序，最终选取若干高质量证据传入生成模型。为了便于维护，原本较长的 retrieve 逻辑被拆分为多个文件，每个文件承担单一职责，使代码结构更加清晰。

## 5.4 问答生成实现

问答生成模块将检索到的证据整理为提示词，要求大语言模型依据证据回答，不得脱离材料随意编造。提示词中包含用户问题、参考检索问题、证据列表和回答要求。对于证据不足的情况，系统会提示用户当前知识库未检索到充分依据，而不是强行生成确定性结论。答案生成采用流式返回方式，前端可以实时显示模型输出，提升交互体验。

## 5.5 溯源功能实现

溯源功能是系统可信性的关键。系统为进入生成阶段的文档片段分配来源编号，并将来源编号、文档名称、页码或章节、片段内容和相关分数返回前端。前端在答案下方展示“来源1、来源2”等卡片，用户点击后可以展开查看具体命中文档内容。调试页面显示的召回片段数量可设置为 10，而正式问答页面的溯源数量保持为 6 或 8，以兼顾信息充分性和界面简洁性。

## 5.6 历史会话与自动命名

为了接近常见智能问答产品体验，系统实现了历史会话列表。用户可以新建会话、切换会话和清空会话记录。会话标题支持自动命名：当用户提出第一轮问题后，前端根据问题内容生成简短标题，或由后端返回标题建议。这样用户后续可以快速找到之前关于毕业要求、课程学分或学生手册的问题记录。

## 5.7 调试页面实现

调试页面与普通问答页面分离，主要用于开发和维护。系统在问答过程中同步记录查询改写、检索问题、召回文档、重排序结果、缓存命中和各阶段耗时，调试页面可以实时读取这些信息。通过该页面，开发者能够判断某个回答质量不佳究竟是因为问题改写错误、召回片段不足、重排序不合理，还是生成模型没有充分利用证据。

## 5.8 缓存机制实现

为了减少重复计算，系统增加分层缓存。对于相同或相似问题，系统可以复用查询改写结果、检索结果或生成结果。缓存机制既能提升响应速度，也能降低外部模型调用失败对系统的影响。当大模型改写、多查询扩展或 HyDE 调用失败时，系统提供 fallback 逻辑，继续使用原始问题进行检索，保证系统不会因单个增强步骤失败而完全不可用。

# 第6章 系统测试与结果分析

## 6.1 测试环境

系统在 Windows 环境下进行测试，Python 运行环境由 Anaconda 管理，后端服务通过 Uvicorn 启动，浏览器访问本地地址进行功能验证。测试文档包括培养方案、毕业要求、学生手册以及项目相关 Markdown 文档。测试重点包括文档入库、问答响应、溯源展示、历史会话、调试页面和异常降级。

## 6.2 功能测试

功能测试结果表明，系统能够完成多格式文档解析和知识库构建，用户可以在问答页面进行自然语言提问，系统能够流式返回答案。点击来源卡片后，前端能够展示命中文档的具体内容，解决了“只给来源编号但无法核验原文”的问题。历史会话列表能够保存多个问题记录，并根据首轮问题自动生成会话标题。调试页面能够在问答时同步展示检索片段和排序结果。

## 6.3 典型问题测试

以“人工智能和软件工程毕业要求区别”为例，该问题属于跨专业比较问题。系统首先识别出“人工智能”和“软件工程”两个专业实体，然后构造面向两个专业的比较查询，从培养方案和毕业要求相关文档中召回片段。测试过程中发现，如果进入答案生成的来源数量过少，可能导致某个专业的“171 学分”等关键信息虽在后续来源中存在但未被模型引用。针对这一问题，系统调整了调试页面展示片段数量，并优化比较类问题的召回和证据选择，使两个专业的关键信息都更容易进入生成上下文。

## 6.4 性能与可用性分析

系统响应时间主要受文档检索、重排序和大模型生成影响。向量检索和 BM25 检索耗时相对较低，重排序会随着候选片段数量增加而增加耗时，生成阶段则与模型服务状态和答案长度有关。通过缓存机制，重复问题的响应速度明显提升。界面方面，类似 ChatGPT 的布局降低了使用门槛，独立调试页面避免了普通用户界面被过多技术信息干扰。

## 6.5 问题与改进

测试中也发现了一些问题。首先，文档格式复杂时，表格结构和页码信息可能无法完全还原，影响精确溯源。其次，比较类问题对召回平衡性要求较高，如果一个专业的证据召回更多，模型可能忽略另一个专业的信息。再次，当外部大模型接口连接异常时，改写和 HyDE 等增强步骤会进入 fallback，回答质量可能下降。后续可通过更精细的结构化解析、专业字段标准化、证据覆盖约束和本地模型服务稳定性优化进一步提升系统效果。

# 第7章 总结与展望

## 7.1 总结

本文设计并实现了一套基于大模型的智能学业问答系统。系统围绕高校学业咨询场景，采用 RAG 架构构建本地知识库，将大语言模型与学校文档结合，实现了自然语言问答、文档溯源、历史会话和检索调试等功能。项目支持多格式文档解析入库，结合向量检索、BM25、重排序、多查询扩展和缓存机制提升问答效果。前端界面参考 ChatGPT 的交互方式，并将调试页面独立出来，既方便普通用户使用，也方便开发者优化系统。

通过测试可以看出，系统能够较好处理培养方案、毕业要求、课程学分等学业问题，并能提供可核验的证据来源。相比传统关键词搜索，本系统在自然语言理解、跨文档整合和答案可读性方面具有明显优势；相比直接使用大模型问答，本系统通过本地知识检索和溯源机制降低了幻觉风险。

## 7.2 展望

后续工作可以从以下方向展开。第一，进一步增强文档结构化解析能力，特别是对 Word 和 PDF 中复杂表格、目录和页码的识别。第二，引入更严格的证据覆盖策略，使比较类问题能够保证每个比较对象都有充分证据进入上下文。第三，增加用户反馈机制，让用户对答案和来源进行评价，并用于后续检索参数优化。第四，探索与学校教务系统或数据库对接，实现课程、学分和通知信息的自动更新。第五，在权限控制和部署方面进一步完善，使系统能够从本地演示版本扩展为可在学院内部使用的服务。

# 系统主要模块说明

| 模块 | 主要功能 | 实现说明 |
| --- | --- | --- |
| 文档处理模块 | 解析、清洗、切分、入库 | 支持常见 PDF/Word/Excel/MD/TXT |
| 检索模块 | 语义召回、关键词召回、重排序 | 结合向量检索、BM25、专业过滤和 reranker |
| 问答模块 | 构造提示词并生成答案 | 要求模型依据证据回答并返回来源编号 |
| 前端模块 | 聊天、历史会话、来源展开 | 实现类似 ChatGPT 的问答体验 |
| 调试模块 | 展示检索过程和命中片段 | 用于定位召回和生成问题 |
| 缓存模块 | 缓存改写、检索和回答结果 | 提升重复问题响应速度 |

# 参考文献

[1] Lewis P, Perez E, Piktus A, et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks[J]. Advances in Neural Information Processing Systems, 2020.

[2] Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need[C]. Advances in Neural Information Processing Systems, 2017.

[3] Devlin J, Chang M W, Lee K, et al. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding[C]. NAACL, 2019.

[4] Reimers N, Gurevych I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks[C]. EMNLP, 2019.

[5] Robertson S, Zaragoza H. The Probabilistic Relevance Framework: BM25 and Beyond[J]. Foundations and Trends in Information Retrieval, 2009.

[6] FastAPI Documentation. FastAPI Framework[EB/OL].

[7] Chroma Documentation. Chroma Vector Database[EB/OL].

[8] LangChain Documentation. Building applications with LLMs through composability[EB/OL].

[9] 北京智源人工智能研究院. BGE Text Embedding Model[EB/OL].

[10] 教育部. 普通高等学校本科专业类教学质量国家标准[M]. 北京: 高等教育出版社, 2018.

[11] Karpukhin V, Oguz B, Min S, et al. Dense Passage Retrieval for Open-Domain Question Answering[C]. EMNLP, 2020.

[12] Guu K, Lee K, Tung Z, et al. REALM: Retrieval-Augmented Language Model Pre-Training[C]. ICML, 2020.

[13] Khattab O, Zaharia M. ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT[C]. SIGIR, 2020.

[14] Gao L, Ma X, Lin J, et al. Precise Zero-Shot Dense Retrieval without Relevance Labels[C]. ACL, 2023.

[15] Izacard G, Grave E. Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering[C]. EACL, 2021.

[16] Gao L, Ma X, Lin J, et al. HyDE: Precise Zero-Shot Dense Retrieval without Relevance Labels[EB/OL]. arXiv, 2022.

[17] Malkov Y A, Yashunin D A. Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs[J]. IEEE TPAMI, 2020.

[18] Johnson J, Douze M, Jégou H. Billion-scale Similarity Search with GPUs[J]. IEEE Transactions on Big Data, 2019.

[19] Mozilla Developer Network. Streams API Documentation[EB/OL].

[20] Python Software Foundation. Python Documentation[EB/OL].

# 致谢

在本次毕业设计完成过程中，指导教师在选题分析、系统设计、功能实现和论文撰写等方面给予了耐心指导和帮助，使我能够逐步明确研究方向并完成系统开发。在项目实现过程中，我进一步理解了大语言模型、检索增强生成、向量数据库和 Web 系统开发等知识，也提升了问题分析、工程实现和调试优化能力。感谢同学和朋友在系统测试与问题反馈方面给予的支持。最后，感谢学院提供的学习环境和实践机会，使我能够将所学知识应用到实际项目中。
