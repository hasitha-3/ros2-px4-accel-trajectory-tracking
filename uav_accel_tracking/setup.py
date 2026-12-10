from setuptools import setup

package_name = "uav_accel_tracking"

setup(
    name=package_name,
    version="0.0.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/track.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="student",
    maintainer_email="student@example.com",
    description="Acceleration tracking for quadrotor",
    license="MIT",
    entry_points={
        "console_scripts": [
            "accel_tracker = uav_accel_tracking.accel_tracker:main",
            "plot_results = uav_accel_tracking.plot_results:main",
        ],
    },
)
