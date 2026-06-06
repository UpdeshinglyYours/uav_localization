import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/disguised_as_updesh/geolocalization_ws/install/geolocalization'
