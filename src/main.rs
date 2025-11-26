use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use arrow::array::{ArrayRef, RecordBatch, StringArray, TimestampMillisecondArray, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use chrono::{DateTime, Datelike,  Utc};
use clap::Parser;
use flate2::read::MultiGzDecoder;
use once_cell::sync::Lazy;
use parquet::arrow::arrow_writer::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;
use regex::Regex;
use walkdir::WalkDir;

const BATCH_SIZE: usize = 20_000;

/// A high-performance, parallel CLI to process S3 access logs into daily Parquet files.
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// One or more input directories containing gzipped S3 log files.
    #[arg(required = true)]
    input_dirs: Vec<PathBuf>,

    /// The output directory where Parquet files will be saved.
    #[arg(short, long)]
    output_dir: PathBuf,
}

/// Represents a single parsed S3 access log entry.
#[derive(Debug, Clone)]
struct S3LogEntry {
    bucket: String,
    timestamp: DateTime<Utc>,
    remote_ip: String,
    requester: String,
    requester_account: String,
    // request_id: String,
    operation: String,
    key: String,
    key_extension: String,
    key_region: String,
    http_status: String,
    referer: String,
    user_agent: String,
    bytes_sent: u64,
    time_ms: u64,
}

type DailyLogs = HashMap<(i32,u32), Vec<S3LogEntry>>;

/// A thread-safe manager for writing to multiple Parquet files.
struct ParquetWriterManager {
    writers: HashMap<(i32,u32), ArrowWriter<File>>,
    output_dir: PathBuf,
    schema: SchemaRef,
}

impl ParquetWriterManager {
    fn new(output_dir: PathBuf, schema: SchemaRef) -> Self {
        Self {
            writers: HashMap::new(),
            output_dir,
            schema,
        }
    }

    /// Writes a batch of logs, creating a new writer if necessary.
    fn write_batch(&mut self, date: (i32,u32), logs: &[S3LogEntry]) -> Result<(), anyhow::Error> {
        let schema_clone = self.schema.clone(); // Clone schema before mutable borrow
        let writer: &mut ArrowWriter<File> = self.writers.entry(date).or_insert_with(|| {
            let filename = format!("{}-{:02}.parquet", date.0, date.1);
            let output_path = self.output_dir.join(filename);
            let file = File::create(output_path).expect("Failed to create file");
            let props = WriterProperties::builder()
                .set_compression(Compression::ZSTD(ZstdLevel::try_new(9).unwrap()))
                .build();
            ArrowWriter::try_new(file, schema_clone, Some(props))
                .expect("Failed to create ArrowWriter")
        });

        // Call the standalone function, which doesn't borrow `self`
        let batch: RecordBatch = create_record_batch(logs, self.schema.clone())?;
        writer.write(&batch)?;
        Ok(())
    }

    /// Closes all open file writers.
    fn close_all(self) -> Result<(), anyhow::Error> {
        for (_, writer) in self.writers {
            writer.close()?;
        }
        Ok(())
    }
}

/// Defines the Arrow schema for our S3 log data.
fn get_arrow_schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("bucket", DataType::Utf8, false),
        Field::new(
            "timestamp",
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            false,
        ),
        Field::new("remote_ip", DataType::Utf8, false),
        Field::new("requester", DataType::Utf8, true),
        Field::new("requester_account", DataType::Utf8, true),
        // Field::new("request_id", DataType::Utf8, false),
        Field::new("operation", DataType::Utf8, false),
        Field::new("key", DataType::Utf8, true),
        Field::new("key_region", DataType::Utf8, true),
        Field::new("key_extension", DataType::Utf8, true),
        Field::new("http_status", DataType::Utf8, false),
        Field::new("referer", DataType::Utf8, true),
        Field::new("user_agent", DataType::Utf8, true),
        Field::new("bytes_sent", DataType::UInt64, true),
        Field::new("time_ms", DataType::UInt64, true),
    ]))
}

/// Converts log entries into an Arrow RecordBatch. (Moved out of impl to fix borrow error)
fn create_record_batch(
    logs: &[S3LogEntry],
    schema: SchemaRef,
) -> Result<RecordBatch, anyhow::Error> {
    let timestamps: arrow::array::PrimitiveArray<arrow::datatypes::TimestampMillisecondType> = TimestampMillisecondArray::from_iter_values(
        logs.iter()
            .map(|log| log.timestamp.timestamp_millis()),
    )
    .with_timezone("UTC");
    let columns = vec![
        Arc::new(StringArray::from_iter_values(
            logs.iter().map(|log| &log.bucket),
        )),
        Arc::new(timestamps) as ArrayRef,
        Arc::new(StringArray::from_iter_values(
            logs.iter().map(|log| &log.remote_ip),
        )),
        Arc::new(StringArray::from_iter_values(
            logs.iter().map(|log| &log.requester),
        )),
        Arc::new(StringArray::from_iter_values(
            logs.iter().map(|log| &log.requester_account),
        )),
        // Request ID is around 60% of the resulting file size !
        // Arc::new(StringArray::from_iter_values(
        //     logs.iter().map(|log| &log.request_id),
        // )),
        Arc::new(StringArray::from_iter_values(
            logs.iter().map(|log| &log.operation),
        )),
        Arc::new(StringArray::from_iter_values(
            logs.iter().map(|log| &log.key),
        )),
        Arc::new(StringArray::from_iter_values(
            logs.iter().map(|log| &log.key_region),
        )),
        Arc::new(StringArray::from_iter_values(
            logs.iter().map(|log| &log.key_extension),
        )),
        Arc::new(StringArray::from_iter_values(
            logs.iter().map(|log| &log.http_status),
        )),
        Arc::new(StringArray::from_iter_values(
            logs.iter().map(|log| &log.referer),
        )),
        Arc::new(StringArray::from_iter_values(
            logs.iter().map(|log| &log.user_agent),
        )),
        Arc::new(UInt64Array::from_iter_values(
            logs.iter().map(|log| log.bytes_sent),
        )) as ArrayRef,
        Arc::new(UInt64Array::from_iter_values(
            logs.iter().map(|log| log.time_ms),
        )) as ArrayRef,
    ];

    RecordBatch::try_new(schema, columns).map_err(Into::into)
}

fn requester_account_id(arn: &str) -> Option<&str> {
    let parts: Vec<&str> = arn.split(':').collect();
    if parts.len() >= 5 {
        return Some (parts[4]);
    }
    None

}

// #[derive(Debug, PartialEq)]
pub struct S3LogEntryStr<'a> {
    pub bucket: &'a str,
    pub timestamp: &'a str,
    pub remote_ip: &'a str,
    pub requester: &'a str,
    pub requester_account: &'a str,
    pub operation: &'a str,
    pub key: &'a str,
    pub http_status: &'a str,
    pub bytes_sent: u64,
    pub time_ms: u64,
    pub referer: &'a str,
    pub user_agent: &'a str,
}

impl<'a> S3LogEntryStr<'a> {
    pub fn parse(line: &'a str) -> Option<Self> {
        // S3 logs cleverly use quotes as robust delimiters. We can split by '"'.
        // This gives us chunks of text that can be safely split by whitespace.
        let mut parts = line.split('"');

        // Part 1: Everything before the first quote
        let initial_chunk = parts.next()?; // e.g., "bucket_owner bucket [timestamp] ip..."
        let mut initial_fields = initial_chunk.split_whitespace();

        // Skip bucket owner
        initial_fields.next()?;
        let bucket = initial_fields.next()?;
        
        // The timestamp is in brackets, e.g., "[10/Feb/2024...]"
        // We can find the start and end and slice it out directly.
        let ts_start = initial_chunk.find('[')? + 1;
        let ts_end = initial_chunk.find(']')?;
        let timestamp_str = &initial_chunk[ts_start..ts_end];

        let mut post_ts_fields = initial_chunk[ts_end + 1..].split_whitespace();
        let remote_ip = post_ts_fields.next()?;
        let requester = post_ts_fields.next()?;
        let requester_account = requester_account_id(&requester).unwrap_or_default();

        // Skip request_id
        post_ts_fields.next()?;
        let operation = post_ts_fields.next()?;
        let key = post_ts_fields.next()?;

        // Part 2: The request string (e.g., "GET /path HTTP/1.1"), which we skip
        parts.next()?;

        // Part 3: Everything between the request and the referer
        let middle_chunk = parts.next()?; // e.g., " 200 - 1234 5678..."
        let mut middle_fields = middle_chunk.split_whitespace();
        let http_status = middle_fields.next()?;
        // Skip error code
        middle_fields.next()?;
        let bytes_sent_str = middle_fields.next()?;
        // Skip object size
        middle_fields.next()?;
        let time_ms_str = middle_fields.next()?;

        // Part 4: The referer string
        let referer = parts.next()?;

        // Part 5: A space between the quotes
        parts.next()?;

        // Part 6: The user agent string
        let user_agent = parts.next()?;

        // Parse numbers at the end. This is one of the few places work is actually done.
        // Using a library like lexical-core can be slightly faster than the stdlib.
        let bytes_sent = bytes_sent_str.parse().unwrap_or(0);
        let time_ms = time_ms_str.parse().unwrap_or(0);

        Some(Self {
            bucket,
            timestamp,
            remote_ip,
            requester,
            requester_account,
            operation,
            key,
            http_status,
            bytes_sent,
            time_ms,
            referer,
            user_agent,
        })
    }
}


/// Uses a regular expression to robustly parse a standard S3 access log line.
fn parse_s3_log_line(line: &str) -> Result<S3LogEntry, String> {
    static RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            r#"^(\S+) (\S+) \[([^\]]+)\] (\S+) (\S+) (\S+) (\S+) (\S+) "([^"]*)" (\S+) (\S+) (\S+) (\S+) (\S+) (\S+) "([^"]*)" "([^"]*)"(?:\s(\S+))?.*$"#
        ).unwrap()
    });

    let caps = RE
        .captures(line)
        .ok_or_else(|| format!("Line does not match S3 log format: '{}'", line))?;

    let get_cap = |i: usize| -> &str { caps.get(i).map_or("-", |m| m.as_str()) };

    let bucket = get_cap(2).to_string();
    let timestamp_str = get_cap(3);
    let remote_ip = get_cap(4).to_string();
    let requester = get_cap(5).to_string();
    let requester_account = requester_account_id(&requester).unwrap_or_default().to_string();
    // let request_id = get_cap(6).to_string();
    let operation = get_cap(7).to_string();
    let key: String = get_cap(8).to_string();
    let time_ms = get_cap(14).to_string().parse::<u64>().unwrap_or(0);
    let http_status = get_cap(10).to_string();
    let referer: String = get_cap(16).to_string();
    let user_agent: String = get_cap(17).to_string();

    let bytes_sent = get_cap(12).to_string().parse::<u64>().unwrap_or(0);
    let key_path = key.as_str();
    let path = Path::new(key_path);
    let key_extension = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_string())
        .unwrap_or_default();

    let key_region = path
        .iter()
        .nth(1)
        .and_then(|s| s.to_str())
        .map(|s| s.to_string())
        .unwrap_or_default();

    let timestamp = DateTime::parse_from_str(timestamp_str, "%d/%b/%Y:%H:%M:%S %z")
        .map(DateTime::from)
        .map_err(|e| format!("Failed to parse timestamp '{}': {}", timestamp_str, e))?;

    Ok(S3LogEntry {
        bucket,
        timestamp,
        remote_ip,
        requester,
        requester_account,
        // request_id,
        operation,
        key,
        key_extension,
        key_region,
        http_status,
        bytes_sent,
        referer,
        time_ms,
        user_agent,
    })
}

fn main() -> Result<(), anyhow::Error> {
    let args = Args::parse();
    fs::create_dir_all(&args.output_dir)?;

    // println!("Scanning for log files in {}...", args.input_dir.display());
    let files_to_process: Vec<PathBuf> = args
        .input_dirs
        .par_iter()
        .flat_map(|dir| {
            WalkDir::new(dir)
                .into_iter()
                .filter_map(|e| e.ok())
                .filter(|e| {
                    e.path().is_file() && e.path().extension().map_or(false, |ext| ext == "gz")
                })
                .map(|e| e.path().to_path_buf())
                .collect::<Vec<_>>()
        })
        .collect();

    if files_to_process.is_empty() {
        println!("No .gz files found to process.");
        return Ok(());
    }

    println!(
        "Found {} files. Starting parallel processing...",
        files_to_process.len()
    );

    let schema = get_arrow_schema();
    let writer_manager = Arc::new(Mutex::new(ParquetWriterManager::new(
        args.output_dir.clone(),
        schema,
    )));

    files_to_process.par_iter().for_each(|path| {
        let             start =  Instant::now();

        match process_and_write_file_in_batches(path, writer_manager.clone()) {
            Ok(_) => println!("Processed file: {} - {} ms", path.display(), start.elapsed().as_millis()),
            Err(e) => eprintln!("\n[ERROR] Failed to process file {}: {}", path.display(), e)
        }

        // println!("\t{} ms", start.elapsed().as_millis());
    });

    println!("\nFinalizing Parquet files...");
    let manager = match Arc::try_unwrap(writer_manager) {
        Ok(mutex) => mutex.into_inner().unwrap(),
        Err(_) => panic!(
            "Failed to get exclusive access to writer manager: outstanding references exist."
        ),
    };

    manager.close_all()?;

    println!("\nAll tasks finished!");
    Ok(())
}

/// Processes a single file in batches and sends them to the writer manager.
fn process_and_write_file_in_batches(
    path: &Path,
    manager: Arc<Mutex<ParquetWriterManager>>,
) -> Result<(), anyhow::Error> {
    let file = File::open(path)?;
    let reader = BufReader::new(MultiGzDecoder::new(file));

    let mut buffer: Vec<S3LogEntry> = Vec::with_capacity(BATCH_SIZE);
    // let line_buf = Vec::new();

    for line in reader.lines() {
        let line_str = line?;
        if line_str.starts_with('#') || line_str.is_empty() {
            continue;
        }

        if let Ok(log_entry) = parse_s3_log_line(&line_str) {
            buffer.push(log_entry);
        }

        if buffer.len() >= BATCH_SIZE {
            flush_buffer_to_manager(&mut buffer, &manager)?;
        }
    }
    // println!("writing");

    // Flush any remaining logs in the buffer
    if !buffer.is_empty() {
        flush_buffer_to_manager(&mut buffer, &manager)?;
    }

    Ok(())
}

/// Flushes the buffer by grouping logs and sending them to the writer manager.
fn flush_buffer_to_manager(
    buffer: &mut Vec<S3LogEntry>,
    manager: &Arc<Mutex<ParquetWriterManager>>,
) -> Result<(), anyhow::Error> {
    let mut daily_batches: DailyLogs = HashMap::new();
    for log in buffer.drain(..) {
        daily_batches
            .entry((log.timestamp.naive_utc().year(), log.timestamp.naive_utc().month()))
            .or_default()
            .push(log);
    }

    let mut manager_guard = manager.lock().unwrap();
    for (date, logs) in daily_batches {
        manager_guard.write_batch(date, &logs)?;
    }
    // manager_guard.

    Ok(())
}
