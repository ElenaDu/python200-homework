Part 1: Warmup — Cloud Concepts

Question 1. What is the core economic model of cloud computing, and how does it differ from owning your own servers?

The core economic model of cloud computing is pay-as-you-go. Instead of buying and maintaining your own servers, you rent computing resources from a cloud provider and pay for what you use. This means you don't need to make a large upfront investment in hardware, and you can scale resources based on your needs.

Question 2. 

Vertical scaling means increasing the resources of one machine, such as adding more CPU power, RAM, or a faster GPU. Horizontal scaling means adding more machines to share the workload.
For example, vertical scaling could be used for a company database that becomes slower as the amount of stored data grows. Upgrading the server with more RAM and CPU power could improve its performance.
Horizontal scaling could be used for an online shopping website during a holiday sale. Adding more servers would allow the website to handle more customer requests without putting all the workload on one machine.


1) A web app grows from 1,000 to 100,000 users per day after a viral launch: Horizontal scaling is a good choice because multiple servers can handle incoming requests at the same time.

2) ML model training is too slow and needs a faster GPU and more RAM: Vertical scaling is the right choice because the existing machine needs more powerful hardware to process the model faster.

3) A data pipeline grows from 10 to 10,000 files per run, and the work can be split across machines: Horizontal scaling is a good choice because multiple machines can process different files in parallel, reducing the total processing time.


Question 3.

Gmail — SaaS. It is a ready-to-use email application, so users do not need to manage the infrastructure or software.

Azure Virtual Machines — IaaS. Azure provides virtual servers, while the user is responsible for managing the operating system and installed applications.

AWS S3 (Simple Storage Service) — IaaS. It provides cloud storage for files and objects, while the user manages the stored data, buckets, and access permissions.

GitHub Codespaces — PaaS. It provides a ready-to-use cloud development environment without requiring developers to configure and maintain the underlying infrastructure.

Snowflake — SaaS. It provides a fully managed cloud data platform that users can access without managing the underlying servers or software.

Supabase — BaaS. It provides backend services such as a PostgreSQL database, authentication, APIs, and file storage in one managed platform.

Service Models:

IaaS (Infrastructure as a Service) provides virtual machines, storage, and networking. For example, Azure Virtual Machines lets developers rent servers. Developers manage the operating system, software, and applications.

PaaS (Platform as a Service) provides a managed environment for building and running applications. For example, GitHub Codespaces provides a cloud development environment. Developers focus on their code and dependencies rather than managing the infrastructure.

SaaS (Software as a Service) provides ready-to-use software over the internet. Gmail is an example. The provider manages the software, updates, and infrastructure, while users manage their accounts and content.

Question 4.

A managed data platform like Databricks or Snowflake provides ready-to-use tools for storing, processing, and analyzing data. Unlike using AWS or GCP directly, where developers choose and configure individual services, these platforms provide a more integrated and managed environment.

The main advantage is simplicity: less infrastructure to manage and faster development. The tradeoff is less control and flexibility, as well as possible higher costs and dependence on one platform.


Question 5.

The cloud is probably not the right choice when a dataset fits comfortably on a single machine and does not require significant computing power. In this situation, processing data locally is often faster and cheaper, especially when building an initial prototype.


Part 2: Warmup — Cloud Landscape

Question 1.

1) Amazon Web Services (AWS) has the broadest service catalog and is commonly used by large enterprises, startups, and nonprofits with engineering staff.

2) Google Cloud Platform (GCP) is strongest in data and machine learning, making it a good fit for organizations working with large-scale analytics or ML infrastructure.

3) Microsoft Azure is strongest in enterprise and government settings because of its integration with Windows, Active Directory, and Microsoft 365, so it is commonly used by large businesses and public-sector organizations.

Question 2.

Access: Supabase is easier for students to sign up for and set up independently, while Azure requires organizational invitations and account configuration.

Pedagogical fit: Supabase uses a relational database with rows and columns, which teaches transferable skills like querying and working with structured data, while Azure Blob Storage mainly stores files.

Pipeline coherence: Supabase makes it easier to organize the course pipeline's raw and enriched data into related tables that students can inspect and debug.

Reflection: When starting a new project, I should evaluate a cloud tool based on how easy it is to access, how well it supports the skills and tasks I need, and how naturally it fits into the project's workflow. The most powerful tool is not always the best choice if a simpler option meets the project's needs.

Question 3.

1) You need to store 10 TB of image files and retrieve them by filename from any machine.
Object storage — Amazon S3 (AWS) stores large amounts of files and allows them to be retrieved from different machines.

2) You need to run an ML training job on a GPU for four hours, then shut it down.
Compute — AWS EC2 provides virtual machines with computing resources, including GPUs, that can be started for a training job and shut down afterward.

3) You need to host a web API that automatically scales up when traffic spikes and scales down when it quiets.
Serverless compute — AWS Lambda lets you run code without managing servers and scales automatically based on demand.

4) You need to send structured data to a large language model and get a text response back.
LLM API — Azure OpenAI Service lets you send data to a large language model and receive a text response.

Question 4.

A project I could build is a weather data application that collects weather information from an API, stores it, and uses it to generate summaries.

Stack:

Google Cloud BigQuery for storing and analyzing the weather data.
Supabase for the application's relational database.
AWS Lambda for running data-processing tasks.

Consolidating to one provider could make the project easier to manage because the services may work together more smoothly, and there may be fewer accounts and configurations to maintain. However, I might give up access to specialized services from other providers, such as BigQuery's analytics capabilities or Supabase's convenient relational database features.