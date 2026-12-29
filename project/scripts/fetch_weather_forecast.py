"""Open-Meteo 예보를 받아 runtime/weather_forecast.csv에 추가합니다."""

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data import weather
from data.daily_features import KST


def main(argv=None):
    today = datetime.now(KST).date().isoformat()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=today, help="시작 날짜(KST), 기본 오늘")
    parser.add_argument("--end", default=today, help="종료 날짜(KST), 기본 오늘")
    args = parser.parse_args(argv)
    url = weather.HISTORICAL_URL if args.end < today else weather.LIVE_URL
    points = weather.fetch_daily(args.start, args.end, url)
    weather.save_live(points)
    print(f"{len(points)}일 예보 저장: {weather.LIVE_CSV}")


if __name__ == "__main__":
    main()
