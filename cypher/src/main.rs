#[tokio::main]
async fn main() -> std::process::ExitCode {
    cypher::cli::run().await
}
