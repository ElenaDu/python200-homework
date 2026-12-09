The Supabase project Python200 has been set up.

Scenario A – Lightweight Compute

I configured an Amazon EC2 t3.micro instance in the US East (N. Virginia) region using On-Demand pricing. The instance runs approximately 160 hours per month (8 hours a day, 5 days a week). The estimated cost is $0.0104 per hour, or $1.66 per month. I was surprised by how inexpensive it is to run a lightweight cloud instance, especially when it is only used during working hours.


Scenario B – Heavy Analytics Workload

I configured an EC2 p3.2xlarge instance with 8 vCPUs and one NVIDIA V100 GPU, running continuously for 730 hours per month. I also added an RDS db.m5.large database instance and an S3 Standard storage bucket with 1 TB of data. The total estimated monthly cost is $2,529.46, with an annual cost of $30,353.52. I was surprised by how expensive the GPU instance is, as it accounts for most of the overall cost.

Comparison

The two scenarios demonstrate a significant difference between lightweight computing and GPU-intensive workloads. The GPU instance is worth the investment for demanding tasks such as machine learning training and heavy analytics that benefit from GPU acceleration. For simpler applications that do not require a GPU, a smaller instance like t3.micro is a much more cost-effective option.

Video link: https://go.screenpal.com/watch/cOlQernaO0A