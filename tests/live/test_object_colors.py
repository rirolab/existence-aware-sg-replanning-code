import unittest

from probabilistic_voxel_sg.visualization.object_colors import object_color_rgb


class ObjectColorTest(unittest.TestCase):
    def test_task_objects_use_visually_distinct_colours(self):
        object_ids = (
            "compact_refrigerator_1", "big_wooden_shelf_1",
            "black_tabletop_gas_stove_1", "countertop_1", "silver_sink_calibration_1",
            "big_aluminum_pot_0001", "green_bowl_0001", "purple_onion_0001",
            "small_glass_salt_shaker_0001", "tomato_with_stem_0001", "yellow_potato_0001",
        )
        colours = [object_color_rgb(object_id) for object_id in object_ids]
        self.assertEqual(len(colours), len(set(colours)))


if __name__ == "__main__":
    unittest.main()
