import gpxpy
import math

class GPS_PARSER:
    def __init__(self, filepath=None):
        self.filepath = filepath
        self.gps_data = []
    
    def parse(self):
        last_latitude = 0
        last_longitude = 0
        d =0

        with open(self.filepath, 'rb') as f:
            parsed_data =gpxpy.parse(f)

        for track in parsed_data.tracks:
            for segment in track.segments:
                for point in segment.points:
                    
                    lat_radian = point.latitude * (math.pi/180)
                    long_radian = point.longitude * (math.pi/180)
                    if (not last_latitude == 0 and not last_longitude == 0):
                        d = 6371000 * math.acos(math.sin(last_latitude) * math.sin(lat_radian) + math.cos(last_latitude) * math.cos(lat_radian) * math.cos(long_radian - last_longitude))

                    self.gps_data.append({
                        "datetime": point.time,
                        "latitude": point.latitude,
                        "longitude": point.longitude,
                        "elevation": point.elevation,

                        'distance_covered': d
                    })

                    last_latitude = lat_radian
                    last_longitude = long_radian

        return self.gps_data



