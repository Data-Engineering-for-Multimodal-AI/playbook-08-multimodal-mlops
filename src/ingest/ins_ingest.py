import os
import pandas as pd
import numpy as np
from typing import Optional
import json

from src.utils import get_pipeline_logger, load_schema, get_param

logger = get_pipeline_logger("ins_ingest")


_INS_COLUMNS = [
    "timestamp", "velocity_north", "velocity_east", "velocity_down", "roll", "pitch", "yaw"
]
# RobotCar sensor metadata occupies slots 1 through 8, even when an exporter
# changes the names of the timestamp or motion fields.
_ROBOTCAR_METADATA = [
    "ins_status", "latitude", "longitude", "altitude", "northing", "easting", "down", "utm_zone"
]
_ROBOTCAR_INS_POSITIONS = (0, 9, 10, 11, 12, 13, 14)


def load_ins_data(source_path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read the required INS columns or stop ingestion with a file-specific error."""
    logger.info("Loading INS data from %s", source_path)
    try:
        df = pd.read_csv(source_path)
    except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        exc.add_note(f"INS input: {source_path}")
        raise

    missing = [name for name in _INS_COLUMNS if name not in df.columns]
    if missing:
        columns = list(df.columns)
        robotcar_order = (
            len(columns) >= 15
            and columns[1:9] == _ROBOTCAR_METADATA
            and all(
                name not in columns or columns[position] == name
                for position, name in zip(_ROBOTCAR_INS_POSITIONS, _INS_COLUMNS)
            )
        )
        if not robotcar_order:
            raise ValueError(f"{source_path}: missing required INS column(s): {', '.join(missing)}")
        df = df.rename(columns={
            columns[position]: name
            for position, name in zip(_ROBOTCAR_INS_POSITIONS, _INS_COLUMNS)
        })

    df = df[_INS_COLUMNS]
    logger.info("Loaded INS data with %s rows and %s columns", len(df), len(df.columns))
    return df


def process_ins_data(df: pd.DataFrame, resample_rate: Optional[float] = None) -> pd.DataFrame:
    """
    Process INS data by filtering and resampling.
    
    Args:
        df: DataFrame containing INS data
        resample_rate: Optional resampling rate in Hz
        
    Returns:
        Processed DataFrame
    """
    # Check if DataFrame is empty
    if df.empty:
        logger.warning("Empty INS dataframe, skipping processing")
        return df
    
    # Convert timestamp to datetime for resampling
    df['timestamp_ns'] = pd.to_numeric(df['timestamp'])
    df['datetime'] = pd.to_datetime(df['timestamp_ns'], unit='us')
    df.set_index('datetime', inplace=True)
    
    # Remove duplicates
    df = df[~df.index.duplicated(keep='first')]
    
    # Resample if needed
    if resample_rate is not None:
        logger.info(f"Resampling INS data to {resample_rate} Hz")
        # Calculate time period in ns from Hz
        period_ns = int(1e9 / resample_rate)
        period = f"{period_ns}ns"  # pandas period string (ns = nanoseconds)
        
        # Resample using mean
        df = df.resample(period).mean()
        
        # Reset index to get datetime as column
        df.reset_index(inplace=True)
        
        # Convert datetime back to timestamp in microseconds. Ask for microseconds explicitly:
        # pandas 3 keeps the resolution of the input (us here), so the first edition's
        # `astype(np.int64) // 1000` (which assumed nanoseconds) turned microseconds into milliseconds
        df['timestamp'] = df['datetime'].dt.as_unit('us').astype(np.int64)
    else:
        # Reset index if we didn't resample
        df.reset_index(inplace=True)
    
    return df


def ingest_ins_data(output_path: Optional[str] = None) -> pd.DataFrame:
    """
    Ingest INS data, process it, and save to the output directory.
    
    Args:
        output_path: Directory to store processed data
        
    Returns:
        DataFrame with processed INS data
    """
    schema = load_schema()
    source_path = schema['imu']['source_path']
    
    # Get parameters
    if output_path is None:
        output_path = get_param('ingest.imu.output_path')
    resample_rate = get_param('ingest.imu.resample_rate')
    
    # Create output directory
    os.makedirs(output_path, exist_ok=True)
    
    # Load INS data
    df = load_ins_data(source_path)
    
    # Process data
    df_processed = process_ins_data(df, resample_rate)
    
    # Save processed data
    processed_path = os.path.join(output_path, "ins_processed.csv")
    df_processed.to_csv(processed_path, index=False)
    logger.info(f"Saved processed INS data to {processed_path}")
    
    # Create and save summary
    if not df_processed.empty:
        summary = {
            'total_samples': int(len(df_processed)),
            'start_timestamp': int(df_processed['timestamp'].min()),
            'end_timestamp': int(df_processed['timestamp'].max()),
            'duration_seconds': float((df_processed['timestamp'].max() - df_processed['timestamp'].min()) / 1e6),
            'sampling_rate_hz': float(resample_rate if resample_rate else \
                len(df_processed) / ((df_processed['timestamp'].max() - df_processed['timestamp'].min()) / 1e6))
        }
    else:
        summary = {'total_samples': 0, 'error': 'No INS data available'}
    
    summary_path = os.path.join(output_path, "ins_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Ingestion complete. Processed {len(df_processed)} INS samples")
    
    # For backward compatibility, also create imu_processed.csv as a copy
    imu_path = os.path.join(output_path, "imu_processed.csv")
    df_processed.to_csv(imu_path, index=False)
    logger.info(f"Created backward compatibility file at {imu_path}")
    
    return df_processed


if __name__ == "__main__":
    ingest_ins_data() 